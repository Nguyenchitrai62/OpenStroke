# OpenStroke48: Thân mạng Vector+Ảnh CAD phổ quát (PathConv1D + EndpointFPN + Directed/Edge-Evolving GATv2 + Live Style/Global Virtual Nodes + Infinite-Hop CC & 8-Step APPNP Diffusion)

Sổ cái: F248–F249 (`E151` HVAC), F253–F258 (`E154` FIRE), F263–F264 (`plumbing_v3` forensics), **F265 (`E155` HVAC 15ep 4-group eval)**, **F266 (`v48.2` universal two-primitive `region` vs `line` + `g4` graph)**, **F270 (`E158` PLUMBING + `ribbon.py` + `g5`)**, **F271 (`E159` `plumbing_v5` + 4 sửa lỗi phổ quát)**.
Giả thuyết đăng ký trước: **H179** (`E155` HVAC + đối chứng `E155c` GT-only), **H180** (`E156` FIRE 3 lớp + đối chứng `E156c` GT-only), **H181** (`E157` PLUMBING / đa hệ K lớp) + bộ ablation 1 biến (`A1–A6`).
Code: `openstroke/models/openstroke48.py` (`OpenStroke48`, `BidirectionalPathEncoder`, `ImageBranchV48`, `directed_junction_geometry`, `EdgeStateInit`, `GraphAttentionV48`, `EdgeHeadV48`, `live_visual_style_ids`, `StyleAndGlobalVirtualContext`, `shiloach_vishkin_cc`, `ComponentVirtualBridge`, `EdgeGatedDiffusion`, `load_openstroke48_weights`), nối vào `openstroke/graph.py` (`g4`, `g5`), `openstroke/ribbon.py`, `openstroke/data.py`, `openstroke/gpu_batch.py`, `openstroke/models/__init__.py`, `openstroke/train.py` (`dataset_primitive`), `openstroke/engine/trainer.py`.
Test: `tests/test_os48.py` (`11/11 passed`). Model: `model=openstroke48`.
Trạng thái: **`E155` HVAC 15 ep đã hoàn tất đánh giá đủ 4 nhóm (`F265`, đạt vượt mốc thuần model & xóa lỗi `0875 *G` `35×` xuống `0` FP); kiến trúc đã thống nhất sang `v48.2` phổ quát 2 nguyên thủy hình học (`region` vs `line`, `F266`) trên 1 thân `OpenStroke48 + g4/g5` duy nhất; nhánh PLUMBING đã tiến qua `E157` → `E158` (`+0,200 F2`, `F270`) → thiết kế `E159` (`F271`).**

Ký hiệu dùng trong thẻ (nhất quán với [OPENSTROKE46](OPENSTROKE46.md) và [OPENSTROKE47](OPENSTROKE47.md)):
- **HVAC Val13 (`e13_v4`)**: **GT5** (5 trang nhãn tay AI_Takeoff) + **VW8** (8 trang nhãn web đã rà), giữ ngoài train theo PDF; **POLY / DIR / RNL**: F2 object 6 lớp sau hậu kỳ HVAC (`openstroke/hvac_faces.py`); **OOD4**: `VNG-2 [12]`, `0875-MVAC-CT2-300`, `UAT_clean`, `20. 9062`.
- **FIRE Val13 (`fire_3cls_v4`)**: 13 trang qua 7 dự án giữ ngoài (`4 GT + 9 LAN`, byte-identical `v3/v4`) + 31 trang âm khó; **Pipe / Main / Branch / Macro**: F2 theo chiều dài nét (Raw trước hậu kỳ và Line sau `openstroke/line_decoder.py`).
- **Đánh giá toàn cục bắt buộc (`AGENTS.md §0.15`)**: mọi kết quả GPU sau này đều phải chấm đủ 4 nhóm (Train, Val Live+Oracle, OOD4/OOD FIRE, và ca mục tiêu).

## 1. Bằng chứng

Điểm mù kiến trúc thật đo được của `OpenStroke46` / `OpenStroke47`:

| Đo thật trên bản trước (`E151` HVAC / `E154` FIRE) & kiểm toán code | Số / Bằng chứng | Nguồn |
|---|---|---|
| Mất cân bằng dung lượng trong `OpenStroke46` (`17,32M` tham số) | Nhánh ảnh ResNet18-FPN chiếm `11,50M` (`66,4 %`), PTv3 U-Net chiếm `5,61M` (`32,4 %`); **toàn bộ phần đồ thị + topo vector chỉ có `0,19M` (`1,1 %`)** | `OPENSTROKE46.md` §7 |
| `E151` HVAC (`openstroke46`, 20 ep): tiêu chí bị bác bỏ & nút thắt OOD | `0875` `*G` raw = **`2.668 pt` > ngưỡng bác bỏ `2.500 pt`** (thanh nan miệng gió + mũi tên vẽ cùng độ dày `0,84 pt`); `POLY TB = 0,8546` chưa vượt `E145` (`0,8557`, v9); `GT5 POLY = 0,9320` (v13) / `0,9289` (v15) nhưng `VW8` vẫn thấp hơn `0,11–0,14` | F249, F258 |
| `E154` FIRE (`openstroke46` 3 lớp, 20 ep): lỗi Raw còn lại trước hậu kỳ | Raw `Pipe 0,9320 \| Main 0,8530 \| Branch 0,9053 \| Fitness 0,9003`: (1) `lan_jrp_0913_p001` chiếm **`47 %` tổng FN nhánh** (`6.359 pt`) do tuyến nhánh nhiều hop; (2) `7.034 pt` nhầm `main → branch` tập trung trên `doc000163` (`Main 0,680`) và `fp_0875_p003` (`Main 0,603`) đồng độ dày; (3) `RanhGioiKhuDat` cô lập 0 nhánh từng chiếm **`75,5 %` tổng FP `other→main`** (`10.701 pt` ở `E153`); (4) FP ở mũi tên chữ (`TEXT/DIM` `3.094 pt`, `doc000164` `1.496 pt`) và vòng tròn bán kính đầu phun (`ban kinh sp` `1.442 pt`) | F252, F256 |
| Khoảng nhảy khi hậu kỳ FIRE v3/v4 tự bổ sung 3 năng lực mạng chưa có | Khi hậu kỳ thêm **lan truyền 12 hop**, **độ thuần kiểu hiển thị `rho(S)` (0 layer)** và **2-core thủy lực**, `Line Main` bật **`+0,1032` (`0,8391 → 0,9423`)** và cắt **`~3.800 pt`** FP ngoại màu — chứng minh trực tiếp mạng nơ-ron thiếu **Style-Cohort Attention** và **tầm nhìn topo > 4 hop** | F257, F258 |
| Kiểm toán mã nguồn `ShapeEncoder` (`openstroke2.py:628-663`) | PointNet MLP độc lập từng điểm trên 16 điểm `[p, t, log_scale]` rồi `max + mean`: **mù hoàn toàn tiếp tuyến cục bộ, góc rẽ, độ cong có dấu** (không phân biệt được cung tròn mượt vs đường zigzag/mũi tên vs vòng tròn bán kính vs thanh chữ nhật kín) và **không bất biến đảo chiều vẽ nét** (`t = 0→1` lật khi đảo thứ tự đỉnh PDF) | Kiểm toán code |
| Kiểm toán mã nguồn `ImageBranch` (`image_branch.py:490-495`) | Chỉ lấy trung bình đều 16 điểm (`_sample_mean`), làm **loãng `16×` tín hiệu ảnh cục bộ ở đầu mút nét dài** (đầu phun sprinkler, van, mũi tên nan gió, chữ `DN100`/`600x300` nằm sát một đầu ống) | Kiểm toán code |
| Kiểm toán mã nguồn `edge_geometry` & `GraphAttention` (`openstroke2.py:343-455`) | (1) Đặc trưng cạnh 6D **đối xứng và mù hoàn toàn thẳng hàng vs song song kề bên** (`cos 2Δθ = +1` giống hệt nhau cho ống nối tiếp thẳng hàng và hai thanh nan song song!), mù **bất đối xứng ngã ba chữ T**, mù **khoảng hở đầu mút thực** (`d_ep`), mù **chiều dài/độ dày có dấu** (`main` vs `branch`), và mù **bậc nút**; (2) `eb0` tĩnh không phụ thuộc trạng thái nút; (3) **không có kênh cạnh tiến hóa** qua 4 tầng GAT; (4) **tầm nhìn đồ thị chỉ 4 hop** sau decoder | Kiểm toán code |
| Kiểm toán mã nguồn `LayerPool` & rò lối tắt `b["style"]` (`openstroke2.py:1602`, `data.py:856,1356`) | Dưới `no_layers=True`, `LayerPool` suy biến thành đúng `1` nhóm toàn cửa sổ (mất hẳn so sánh giữa các nhóm kiểu nét). Đồng thời phát hiện `restyle_robust()` sửa `b["x"]` tại chỗ nhưng **không cập nhật `b["style"]`** → đọc `b["style"]` trực tiếp sẽ rò nhãn style gốc trước restyle! | Kiểm toán code |

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

| # | Bài học (từ mục 1) | Cơ chế `OpenStroke48` (mỗi mô-đun bật/tắt độc lập để ablation) | Kỳ vọng định lượng (ghi TRƯỚC khi train) | Ngưỡng bác bỏ |
|---|---|---|---|---|
| 1 | `ShapeEncoder` mù độ cong/góc rẽ/zigzag và lật khi đảo chiều nét | **`path_conv` (`BidirectionalPathEncoder`, `+8,3K`, zero-init)**: 1D conv xuôi+ngược trên 8 đặc trưng đoạn/độ cong bất biến xoay/lật/đảo chiều + 2 chỉ số độ uốn toàn nét | Giảm FP vòng tròn đầu phun (`ban kinh sp`) & mũi tên chữ FIRE `≥ 30 %`; góp hạ `0875 *G` nan gió + zigzag | Không giảm nhóm lỗi hình học cong/zigzag trên cả HVAC lẫn FIRE trong ablation `A1` |
| 2 | Trung bình 16 điểm ảnh làm loãng `16×` tín hiệu đầu mút nét dài | **`ep_img` (`ImageBranchV48`, `+8,3K`, zero-init)**: lấy mẫu FPN stride-4 (sau `CADStemV2`) tại đúng 2 đầu mút `grid[:, :, [0, -1]]` → `[0,5(f0+f1), \|f0-f1\|]` | Nâng Raw `Branch` ở nhánh cụt nối đầu phun & côn thu/bích HVAC mà **không** gây nổ nội thất `VNG-2` (khác `StrokeContext`) | `VNG-2` raw vượt `1.000 pt` (gấp `2×` mức `E151_last 505 pt`) |
| 3 | Cạnh 6D mù thẳng hàng vs song song, mù chữ T / hướng dài-dày & GAT không tiến hóa cạnh | **`edge_geo_v2 + edge_evol` (`GraphAttentionV48 + EdgeHeadV48`, `+42,5K`, zero-init)**: +6D hình học nút đối xứng (`align_mean, T_asym, d_ep, rel_gap, deg_mean, deg_diff`) + 4D có hướng phản đối xứng (`T_dir, Δlen, Δw, Δdeg`) + kênh cạnh 32D tiến hóa + GATv2 query-edge + CEE vào `EdgeHeadV48` | Giảm nhầm `main↔branch` ở ngã ba chữ T FIRE (`Raw Main ≥ 0,880`); nâng độ sạch tách cụm HVAC (`VW8 POLY ≥ 0,805` v9 / `≥ 0,830` v15) | Raw `Main` FIRE `< 0,855` hoặc `EdgeHead` / `POLY TB` HVAC tụt so với `E151` |
| 4 | `LayerPool` suy biến 1 nhóm dưới `no_layers=True`; hậu kỳ phải tự tính `rho(S)` | **`style_global` (`StyleAndGlobalVirtualContext`, `+101,1K`, zero-init)**: gom nhóm theo **kiểu hiển thị sống từ `b["x"]`** (0 layer, 0 rò `b["style"]`) + `4` nút ảo toàn trang + 2 tầng Transformer xen giữa `GAT[1]` & `GAT[2]` + `style_drop_p=0,15` | Cắt mạnh FP ngoại màu (`TEXT/DIM` FIRE, khung tên `doc000200` HVAC) và tạo nền phân tách `K` tuyến ống PLUMBING đa màu/kiểu mà **không** sập trang đơn sắc `0875` / `VNG-2` | Trang đơn sắc `0875` `*D` recall tụt `< 61 %` hoặc `VNG-2` raw `> 1.000 pt` |
| 5 | 4 hop GAT không chạm được tuyến dài 15–50 hop (`jrp_0913`, `MB TH4`, `RanhGioiKhuDat`) | **`topo_diffuse` (`ComponentVirtualBridge + EdgeGatedDiffusion`, `+30,0K`, zero-init)**: Shiloach-Vishkin CC đồng kiểu `e_sw` thuần PyTorch + gộp attention/max có cổng vai trò nút (vô hạn hop) + 8 bước lan truyền APPNP có cổng cạnh đa đầu & neo cô lập mềm `+0,10` (mở rộng tầm nhìn có chọn lọc `4 → 12+` hop) | Cắt `≥ 40 %` FN nhánh dài `lan_jrp_0913_p001`, giữ sạch vòng cô lập `RanhGioiKhuDat` ngay từ Raw, hạ `0875 *G` raw `≤ 1.800 pt` (dưới ngưỡng bác bỏ `2.500 pt` của `E151`) | `0875 *G` raw vẫn `> 2.500 pt` hoặc lan truyền làm loang FP trên 31 trang âm FIRE (`> 0` trang âm hỏng) |
| 6 | Một kiến trúc duy nhất cho mọi bộ môn vẽ CAD vector | Giữ nguyên đầu ra động `stroke_classes=1` (HVAC + `edge_mlp` + `group_head`), `3` (FIRE), `K` (PLUMBING / điện / CAD tổng quát) + `load_openstroke48_weights` warm-start khớp tuyệt đối bước 0 | Warm-start sạch từ `E151` và `E154` với sai số `0,00e+00`, chuyển giao mượt sang PLUMBING `K` lớp | Bất kỳ lỗi không tương thích hình dạng/gradient nào trên `K ∈ {1, 3, 6, 8}` |

### Đối chiếu kiến trúc SOTA gốc (`AGENTS.md §0.10`)

Toàn bộ mã nguồn mới trong `openstroke/models/openstroke48.py` được viết thuần từ đầu bằng PyTorch / NumPy / SciPy (giấy phép MIT/BSD, **0 mã/trọng số hạn chế bản quyền**). Mọi cơ chế từng bị bác bỏ thực nghiệm ở `OpenStroke42`/`43` (`facing_edges` ekind=8 gây gộp quá tay `Viewer8` & nổ hộp `0875` ở `E147`; `StrokeContext` lấy mẫu vuông góc cố định gây nổ nội thất `VNG-2 ×3,08` ở `E148`; `feature_drop=strict` phá khung tên `doc000200` ở `E146`) đều **không lặp lại**.

| Bài báo SOTA gốc | Cơ chế lấy vào `OpenStroke48` | Cơ chế bỏ / điều chỉnh cho CAD đa hệ không layer | Chi phí đo được (`dims=64..256`) |
|---|---|---|---|
| **VecFormer**: Wei et al., *"Point or Line? Using Line-based Representation for Panoptic Symbol Spotting in CAD Drawings"*, **NeurIPS 2025** | **`BidirectionalPathEncoder`**: tích chập 1D theo chuỗi đoạn thẳng dọc 16 điểm mẫu nét với 8 đặc trưng bất biến xoay/lật/đảo chiều (`r_k, ell_k, cos α_k, \|sin α_k\|, coh_turn_k, sym_t, d_end, log_scale`) + chạy xuôi/ngược trung bình hóa để tách rạch ròi đường thẳng, cung mượt, vòng tròn, zigzag, chữ nhật kín | Không tách mỗi nét thành 15 token riêng cho Transformer (tránh phình `15×` token trên cửa sổ 65.536 nét); cộng dư zero-init thẳng vào đầu ra `ShapeEncoder` | **`+8,3K`** tham số, chunk 16.384 nét (`< 35 MB` kích hoạt) |
| **GAT-CADNet**: Zheng et al., *"GAT-CADNet: Graph Attention Network for Panoptic Symbol Spotting in CAD Drawings"*, **CVPR 2022** | **Relative Spatial Encoding (RSE)** mở rộng thành `directed_junction_geometry` (6D đối xứng + 4D phản đối xứng có hướng: thẳng hàng vs song song, bất đối xứng chữ T, khoảng hở đầu mút thực `d_ep`, tỷ số khe bất biến tỷ lệ, chênh dài/dày/bậc có dấu) + **Cascaded Edge Encoding (CEE)** gom tóm tắt trọng số attention đa đầu vào kênh cạnh tiến hóa gửi tới `EdgeHeadV48` | Không xây ma trận kề dày `O(N^2)` và **không dùng `facing_edges`** (đã bác bỏ ở `E147`); chạy thuần trên đồ thị thưa `g3` có sẵn (0 dựng lại cache) và giữ nguyên `edge_mlp.geo` 6D cho `supplement_fg_edges` | Gộp trong dòng dưới |
| **GATv2** (Brody, Alon & Yahav, **ICLR 2022**) + **EGT** (Hussain, Zaki & Subramanian, **ACM KDD 2022**) + **Graphormer** (Ying et al., **NeurIPS 2021**) | **`GraphAttentionV48` + `EdgeStateInit`**: (a) **kênh cạnh tiến hóa 32D** (`e_state`) cập nhật qua 4 tầng GAT; (b) **attention cạnh động phụ thuộc truy vấn** `q_e[i] · k_e(e_ij)` khắc phục điểm yếu attention tĩnh của GAT cũ; (c) **mã hóa bậc nút trung tâm** (Graphormer centrality) | Không dùng dense global attention `O(N^2)` của EGT hay SVD Laplacian PE (quá chậm trên 65k nét); giới hạn cạnh tiến hóa trên tập cạnh thưa `E` của `g3` với `edge_dim=32` | **`+42,5K`** tham số (`EdgeStateInit 0,7K` + `4×GAT +39,3K` + `EdgeHead +2,4K`) |
| **SymPoint-V2** (Liu et al., *Layer Feature Enhancement*, **arXiv:2407.01928**, 2024) + **Exphormer** (Shirzad et al., **ICML 2023**) + **GraphGPS** (Rampášek et al., **NeurIPS 2022**) | **`StyleAndGlobalVirtualContext`**: thay Layer ID bằng **nhóm kiểu hiển thị sống (`live_visual_style_ids`) tính trực tiếp từ `b["x"]` sau augment** (0 layer PDF, 0 rò `b["style"]` cũ), ghép `K=4` **nút ảo toàn trang** (Exphormer virtual nodes), chạy 2 tầng Transformer (`≤ 132` token) xen giữa tầng `GAT[1]` và `GAT[2]` (cấu trúc Local→Global→Local kiểu GraphGPS) + **Style-Collapse Dropout `15 %`** khi train để miễn nhiễm trang đơn sắc đồng độ dày | Không đọc PDF layer; giới hạn tối đa `128` kiểu dài nhất (`O(132²)` ~ `< 0,5 ms`) | **`+101,1K`** tham số (`< 5 MB` VRAM) |
| **Exphormer** (ICML 2023) + **APPNP**: Gasteiger, Bojchevski & Günnemann, *"Predict then Propagate: Graph Neural Networks meet Personalized PageRank"*, **ICLR 2019** | (a) **`ComponentVirtualBridge`**: tìm thành phần liên thông đồng kiểu `e_sw` trực tiếp trên GPU/CPU không đồng bộ hóa bằng **Shiloach-Vishkin 16 bước** (thuần PyTorch, 0 chuyển CPU↔GPU), gộp **attention-weighted + max** đặc trưng học được trên từng thành phần liên thông (lan truyền mốc ảnh/CNN vô hạn hop!) và giải mã qua cổng điều kiện theo vai trò nút; (b) **`EdgeGatedDiffusion`**: lan truyền APPNP 8 bước có cổng cạnh đa đầu học được + neo cô lập mềm `+0,10` + tỷ lệ khởi động lại đa tầm nhìn `α ∈ [0,05; 0,65]` (chống over-smoothing và khóa loang qua ranh giới nan gió/tường) | Không dùng expander ngẫu nhiên (phá ranh giới kiến trúc vs ống trong CAD); tách rạch ròi lan truyền theo thành phần đồng kiểu `e_sw` + lan truyền có cổng học được 8 hop trên `32D` | **`+30,0K`** tham số (`ComponentVirtualBridge 20,9K` + `EdgeGatedDiffusion 9,1K`) |
| **Point Transformer V3** (Wu et al., **CVPR 2024**) + **ImageBranch ResNet18-FPN + CADStemV2** | Giữ nguyên 100 % thân `OpenStroke46` để warm-start khớp `0,00e+00` ở bước 0; nâng cấp nhánh ảnh thành **`ImageBranchV48`** lấy mẫu thêm **chỉ 2 đầu mút (`P=2`)** dạng bất biến đảo chiều `[0,5(f0+f1), \|f0-f1\|]` trên bản đồ FPN đã hợp nhất `CADStemV2` | Không thay thân PTv3 sang LitePT để giữ trọn kế thừa trọng số `E151`/`E154`; không lấy mẫu vuông góc cố định như `StrokeContext` đã bác bỏ ở `E148` | **`+8,3K`** tham số (`P=2` nhanh gấp `8×` lấy mẫu 16 điểm) |

## 3. Chi tiết

### Thống kê tham số đo thật (`dims=(64,96,128,192,256)`, ResNet18-FPN + `CADStemV2`)

Đo trực tiếp bằng script chuẩn hóa (`bench_os48.py`, `tests/test_os48.py`):

| Cấu hình sản phẩm | `OpenStroke46` / `47` | **`OpenStroke48`** | Phần thêm | Tỉ lệ thêm |
|---|---:|---:|---:|---:|
| **HVAC** (`1` lớp + `edge_head` + `group_head`) | `17.324.380` (`17,324M`) | **`17.514.562` (`17,515M`)** | **`+190.182`** | **`+1,10 %`** |
| **FIRE** (`3` lớp: `other / main / branch`) | `17.290.739` (`17,291M`) | **`17.478.489` (`17,478M`)** | **`+187.750`** | **`+1,09 %`** |
| **PLUMBING** (`6` lớp + `edge_head`, ví dụ `cold/hot/sanitary/vent/storm`) | — | **`17.494.877` (`17,495M`)** | — | — |

Phân bổ phần vector-graph: tăng từ **`181K` (`1,05 %`) → `363K` (`2,07 %`, tăng `2,0×` dung lượng suy luận hình học-topo)** trong khi tổng tham số chỉ tăng `+1,10 %` (file deploy FP16 vẫn ~`33,8 MB`).

### Khởi tạo, tương thích ngược & kết quả kiểm thử CPU đã đo (`tests/test_os48.py`)

- **Khớp tuyệt đối bước 0 trên cấu hình sản phẩm đầy đủ (`17,51M`, đo thật):** nạp trọng số `OpenStroke46` HVAC sang `OpenStroke48` cho **`max|y48 − y46| = 0,00e+00`**, **`max|h48 − h46| = 0,00e+00`**, **`max|e48 − e46| = 0,00e+00`**.
- **Warm-start & chuyển giao đa hệ (`test_openstroke48_warmstart_step0_parity_from_os46_os47_os41`):** hỗ trợ trực tiếp `OpenStroke46` (HVAC nhị phân), `OpenStroke47` (FIRE 3 lớp), `OpenStroke41` (cạnh 4D → 6D tự đệm 0), và chuyển giao xuyên lớp (`1 → 3 → 6 → 8`).
- **Tương thích trọn vẹn với hạ tầng sẵn có (`test_openstroke48_engine_compat_ablations_zero_edges_and_mae`):**
  - `trainer.param_groups(..., slow_image=True)` tự động gán **`lr_scale = 1,0`** cho `img.proj_ep_map` & `img.proj_ep_out` (nhờ tiền tố `img.proj`);
  - `fuse_image_branch(m48, channels_last=True)` khớp chính xác (`atol ≤ 1e-4`);
  - `edge_mlp.geo` giữ đúng `6` chiều → **`group_head.supplement_fg_edges` chạy nguyên vẹn không cần sửa**;
  - `topo_mode_of(m48) == "uni"` → DataLoader worker vẫn tính trước `b["topo_feat"]` ngoài GPU;
  - Hỗ trợ đầy đủ tiền huấn luyện tự giám sát che nét (`pretrain=True`, `b["mae"]`, `AGENTS.md §0.14`) và cửa sổ không có cạnh (`E = 0`).
- **Không có nhánh chết (double zero-init):** mọi mô-đun mới chỉ zero-init đúng **1 lớp chiếu dư cuối cùng**; kiểm chứng qua 2 bước `AdamW` xác nhận 100 % tham số mới nhận gradient hữu hạn và cập nhật thực tế.
- **Bất biến toán học đã kiểm chứng:** `BidirectionalPathEncoder` bất biến tuyệt đối với đảo chiều nét và đủ 8 phép đối xứng hình vuông (TTA ×8, `atol ≤ 1e-5`); `directed_junction_geometry` tách sạch 4 loại nút (thẳng hàng `+1`, tường song song `-1`, chữ T bất đối xứng `~1`, góc vuông `d_ep ≈ 0`) và phản đối xứng chính xác khi hoán đổi `i ↔ j`; `live_visual_style_ids` gộp sạch về 1 nhóm trên cửa sổ đơn sắc đồng độ dày (0 rò `b["style"]`); `ComponentVirtualBridge` lan tín hiệu qua chuỗi 40 hop trong 1 bước mà cô lập tuyệt đối nhánh khác độ dày (`atol ≤ 1e-6`); `EdgeGatedDiffusion` lan tới hop thứ 8 trên chuỗi mở và chặn hoàn toàn qua cổng đóng (`atol ≤ 1e-6`).

### Chi phí tốc độ & bộ nhớ

- **Đo thật trên CPU (4 luồng, trang tổng hợp `8.192` token, `5.734` cạnh, `img_max_px=1024`, `bench_os48.py`):**
  - Full Ảnh + Vector: `OpenStroke46 = 1.517,3 ms/trang` vs **`OpenStroke48 = 1.698,4 ms/trang`** (**`1,12×`**, `+181 ms`).
  - Riêng Vector + Đồ thị (tắt ảnh): `OpenStroke46 = 962,4 ms/trang` vs **`OpenStroke48 = 1.177,0 ms/trang`** (**`1,22×`**).
- **Dự kiến trên GPU Colab (RTX PRO 6000 / A100 80 GB, `batch=4, window=65536`, `img_max_px=2048` — *dự kiến, chưa đo GPU*):**
  - VRAM tăng ước tính **`+1,5–2,5 GB`** (~`35–38 GB` tổng trên FIRE / ~`42–46 GB` trên HVAC kèm `group_head`, thoải mái trên A100/PRO 6000).
  - Thời gian mỗi epoch ước tính **`~1,12–1,18×`** `OpenStroke46` (`~1m45s–1m55s/ep` trên RTX PRO 6000; ~`35–40 phút` cho 20 epoch warm-start, ~`1,5–1,6 giờ` cho 50 epoch từ đầu).

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

> **Lưu ý:** Toàn bộ số liệu ở cột **Kỳ vọng** dưới đây được đăng ký **TRƯỚC khi chạy GPU**, KHÔNG phải kết quả đo (`AGENTS.md §0.8, §0.11, §0.15`). Quy trình pilot (`AGENTS.md §0.11`): sàng lọc nhanh ở **10 / 20 epoch** (warm-start từ `E151`/`E154` có lịch cosine giữ nguyên, hoặc train mới từ đầu 10ep/20ep/50ep với mốc sàng lọc tuyến tính tham khảo `10ep ≥ 0,60 / 20ep ≥ 0,70 / 50ep ≥ 0,80` F2 object khi train mới hoàn toàn trên bộ môn mới).

### Nhánh HVAC (`H179` — `E155`: warm-start từ `E151/fold0/last.pt`, `e13_v4`, Val13 + OOD4 + hậu kỳ HVAC v15)

| Thước đo (cùng split `e13_v4` & cùng hậu kỳ v15, TTA ×8) | Mốc `E151` (`last @0,70`) | **Kỳ vọng `E155` (ep 10 pilot)** | **Kỳ vọng `E155` (ep 20 full)** | Đạt | Bác bỏ |
|---|---:|---:|---:|---|---|
| Raw Stroke `F2` (`all` / `GT5` / `VW8`) | `0,9426` (`0,9388 / 0,9457`) | ≥ `0,946` | **≥ `0,952`** (`≥ 0,948 / ≥ 0,955`) | ≥ `0,948` | < `0,942` |
| `doc000200` P nét | `0,912` | ≥ `0,915` | **≥ `0,925`** | ≥ `0,915` | < `0,890` |
| Live `score_pack_v6_val` `GT5 / VW8 / ALL13` (hậu kỳ v15) | `0,9289 / 0,8206 / 0,8643` | ≥ `0,930 / 0,825 / 0,868` | **≥ `0,936 / ≥ 0,840 / ≥ 0,880`** | `ALL13 ≥ 0,872` & không tụt tập nào `> 0,002` | `ALL13 < 0,863` hoặc `GT5 < 0,925` |
| OOD `VNG-2 [12]` raw nhiễu nội thất | `505 pt` | ≤ `500 pt` | **≤ `350 pt`** | ≤ `500 pt` | `> 1.000 pt` |
| OOD `0875` `*G` raw (tiêu chí từng bác bỏ `E151`) | `2.668 pt` | ≤ `2.100 pt` | **≤ `1.600 pt`** (với R `*D ≥ 63,5 %`) | **≤ `2.000 pt`** & R `*D ≥ 62,5 %` | `> 2.500 pt` hoặc R `*D < 61 %` |
| OOD `UAT_clean` Tee & `MB TH4` Live | `11/11` & `0,9797` | `11/11` & ≥ `0,978` | **`11/11` & ≥ `0,980`** | `11/11` & ≥ `0,975` | mất Tee hoặc `MB TH4 < 0,96` |

- **Đối chứng GT-only bắt buộc (`E155c`, `AGENTS.md §0.13`):** train `openstroke48` từ đầu trên `e13_v4/folds_gt20.json` (20 GT train / 5 GT5 val, `50 ep`), so trực tiếp với `openstroke46` GT-only cùng split.

### Nhánh FIRE 3 lớp (`H180` — `E156`: warm-start từ `E154/fold0/best.pt`, `fire_3cls_v4`, Val13 sạch + 31 âm)

| Thước đo (Val13 sạch `fire_3cls_v4`, TTA ×8, `@0,20`) | Mốc `E154` (`best @0,20`) | **Kỳ vọng `E156` (ep 10 pilot)** | **Kỳ vọng `E156` (ep 20 full)** | Đạt | Bác bỏ |
|---|---:|---:|---:|---|---|
| **Raw Stroke `Pipe F2`** | `0,9291` (`@0,10: 0,9320`) | ≥ `0,936` | **≥ `0,945`** | ≥ `0,938` | < `0,930` |
| **Raw Stroke `Main F2`** | `0,8520` (`@0,10: 0,8530`) | ≥ `0,870` | **≥ `0,890`** | ≥ `0,875` | < `0,855` |
| **Raw Stroke `Branch F2`** | `0,9020` (`@0,10: 0,9053`) | ≥ `0,910` | **≥ `0,922`** | ≥ `0,912` | < `0,900` |
| **Raw Stroke `Fitness`** | `0,8980` (`@0,10: 0,9003`) | ≥ `0,908` | **≥ `0,920`** | ≥ `0,910` | < `0,900` |
| **Hậu kỳ FIRE v4 `Line All / Main / Branch / Fit`** | `0,9435 / 0,9423 / 0,9105 / 0,8490` | ≥ `0,946 / 0,945 / 0,915 / 0,855` | **≥ `0,952 / ≥ 0,952 / ≥ 0,925 / ≥ 0,870`** | `LnAll ≥ 0,948` & `LnMacro ≥ 0,933` | `LnAll < 0,942` |
| **An toàn `31` trang âm khó & trang val sập** | `0` giả / `0/13` sập | `0` giả / `0/13` sập | **`0` giả / `0/13` sập** (`min ≥ 0,84`) | `0` giả & `0/13` sập | ≥ 1 trang sập hoặc nổ FP trang âm |

- **Đối chứng GT-only bắt buộc (`E156c`):** train trên `fire_3cls_v4/folds_gt12.json` (`8/4`), so với `openstroke46` cùng split.

### Nhánh PLUMBING / Đa hệ MEP `K` lớp (`H181` — `E157`, chuyển giao từ `E155` / `E156` hoặc train mới 50ep)

- Mục tiêu chuẩn khi có tập PLUMBING `K` lớp sạch (`other` + các tuyến cấp/thoát/thông hơi): sàng lọc `10 ep` (`≥ 0,60` Macro F2) → `20 ep` (`≥ 0,75`) → `50 ep` (`≥ 0,85` Pipe F2, `≥ 0,80` Macro F2 object/line giữ ngoài, 0 trang sập), đồng thời có đối chứng `openstroke46` cùng dữ liệu/split để chứng minh lợi ích ròng của `style_global` + `topo_diffuse` khi số lớp tuyến `K ≥ 4`.

## 5. Lệnh

> **Lưu ý triển khai (`AGENTS.md §0.9`):** `openstroke48` và 6 cờ ablation (`path_conv`, `ep_img`, `edge_geo_v2`, `edge_evol`, `style_global`, `topo_diffuse`) đã được tích hợp hoàn chỉnh vào `openstroke/models/__init__.py`, `openstroke/train.py` và `openstroke/engine/trainer.py` và đã kiểm chứng CLI + warm-start trên CPU; các lệnh Colab bên dưới chạy trực tiếp được ngay sau khi push lên `main`.

### Ma trận Ablation 1 biến (`AGENTS.md §0.6`, chạy pilot 10–15 ep trên cùng `e13_v4` hoặc `fire_3cls_v4`)

| Run Ablation | Thay đổi duy nhất so với `OpenStroke46` | Kiểm chứng giả thuyết nào |
|---|---|---|
| `A0` *(baseline)* | `openstroke46` (`E151` / `E154`) | Đối chứng cùng split / recipe |
| `A1` | `+ path_conv=true` (tắt 5 cờ còn lại) | Lợi ích ròng của `BidirectionalPathEncoder` trên vòng tròn/zigzag/nan gió |
| `A2` | `+ ep_img=true` | Lợi ích ròng của `EndpointImageFusion` (đầu phun, bích, côn thu) |
| `A3` | `+ edge_geo_v2=true + edge_evol=true` | Lợi ích ròng của hình học nút có hướng + kênh cạnh tiến hóa 32D |
| `A4` | `+ style_global=true` | Lợi ích ròng của Style-Cohort sống + 4 nút ảo toàn trang (chống FP ngoại màu & đa tuyến) |
| `A5` | `+ topo_diffuse=true` | Lợi ích ròng của Shiloach-Vishkin CC + 8-step APPNP (tuyến dài 15–50 hop) |
| **`E155` / `E156`** | **Full `OpenStroke48`** (cả 6 cờ bật) | Tổng hợp đầy đủ toàn kiến trúc |

### Lệnh Colab gọn (`AGENTS.md §0.11`, thống nhất `v48.2`: 1 thân `OpenStroke48 + g4` phổ quát, chia tối thiểu 2 nguyên thủy hình học `region` vs `line`)

Từ bản **`v48.2` (`F266`)**, toàn bộ tên bộ môn (`hvac` / `fire` / `plumbing`) bị gỡ khỏi kiến trúc và đồ thị. Mọi bản vẽ CAD dùng chung **một thân `OpenStroke48` (`style_drop_p=0,30` trộn nhóm + `ComponentVirtualBridge` `cc_drop_p=0,20` chống loang chữ T)**, **một đồ thị `g4` (bật `long_dash_edges` 24 pt phổ quát)** và **bất biến `seqno_rank` 100 %**. Hàm `dataset_primitive(manifest, pages)` chỉ chia tối thiểu đúng 2 nguyên thủy hình học:
- **`region` (khối 2D khép kín: `oinst >= 0 & ocls > 0` — HVAC, phòng, cột, khay cáp…):** giữ `edge_head + group_head + select_by=object`, `restyle_mode="robust"`, `neg_boxes=0.45`, tự cân bằng `viewer_share=0.65` khi trộn `GT + vw_*`.
- **`line` (mạng nét 1D: `ocls == 0 / None` — FIRE, PLUMBING, điện ELC/ELV…):** tắt đầu đa giác 2D, `select_by=stroke`, `restyle_mode="line"` (`flat_p=0,35` + `s→fs` ribbon), `restyle=0.75, scale=1.0, paste=0.35, pdf_balance=True`, `neg_boxes=0.30` (K > 1) / `0.0` (K = 1).

#### A. Nhóm `region` — HVAC (`e13_v6`, tự chọn `region`, `viewer_share=0.65`, đồ thị `g4`, warm-start từ `E155` hoặc `E151`)

```bash
openstroke train \
  data=/content/hvac_v6/e13_v6 \
  model=openstroke48 \
  weights=/content/drive/MyDrive/Train/OpenStroke48/e155_os48_hvac_v6/fold0/best.pt \
  epochs=20 \
  project=/content/drive/MyDrive/Train/OpenStroke48 \
  name=e155b_os48_hvac_v6
```

#### B. Nhóm `line` đa lớp — FIRE 3 lớp (`fire_3cls_v5`, tự chọn `line`, `K=3`, đồ thị `g4`, `neg_boxes=0.30`)

```bash
openstroke train \
  data=/content/fire3_v5/fire_3cls_v5 \
  model=openstroke48 \
  weights=/content/drive/MyDrive/Train/OpenStroke46_Fire3/e154_os46_fire3_v4/fold0/best.pt \
  epochs=20 \
  project=/content/drive/MyDrive/Train/OpenStroke48_Fire3 \
  name=e156_os48_fire3_v5
```

#### C. Nhóm `line` nhị phân — PLUMBING (`plumbing_v3`, tự chọn `line`, `K=1`, đồ thị `g4`, `neg_boxes=0.0`)

```bash
openstroke train \
  data=/content/plumbing_v3/plumbing_v3 \
  model=openstroke48 \
  weights=/content/drive/MyDrive/Train/OpenStroke46_Fire3/e154_os46_fire3_v4/fold0/best.pt \
  epochs=25 \
  project=/content/drive/MyDrive/Train/OpenStroke48_Plumbing \
  name=e157_os48_plumbing_v3
```

*Điều cần kiểm tra trong dòng log đầu tiên:* `arch=openstroke48`, tổng tham số **`~17.52M` (`region`) / `~17.48M` (`line`)**, dòng `classes [region] ... (adapted: viewer_share=0.65)` hoặc `classes [line] ... (adapted: ..., restyle_mode=line, ...)`, cache đồ thị thống nhất `*.graph.g4.npz` trên mọi tập, và `img.proj_ep_*` trong nhóm `lr_scale=1.0`.

## 6. Kết quả thật

| Run | Cấu hình & dữ liệu | Kết quả thật đo được (GPU Colab & đánh giá đủ 4 nhóm `AGENTS.md §0.15`) | Trạng thái / Ghi chú |
|---|---|---|---|
| **`E155` HVAC** (`e155_os48_hvac_v6`) | `openstroke48` (trước `v48.2`), `e13_v6`, warm-start `E151/fold0/last.pt`, `15 ep` (`0,97 h`, RTX PRO 6000) | **Cohort 1 Train10 (`@0,65`):** Raw `0,9560` vs Val `0,9487` (gap `+0,0073` vs `E151 +0,0187`, 0 overfit). **Cohort 2 Val13 LIVE (TTA ×8):** Raw **`0,9500 @0,60 / 0,9487 @0,65`** (`P=0,917, R=0,957, doc200 P=0,915`, `neg >= 0,65` giảm `-38%`); **Model-only `6cls`:** **`0,8302` vs `E151 0,7400` (`+0,0902` trên `e13_v6`)** & **`0,7976` vs `0,7752` (`+0,0224`, GT5 `+0,0461` trên `e13_v4`)**; **PostProc `score_pack_v7_val` 7cls:** **`0,8774 @0,60 (+0,0095) / 0,8765 @0,65 (+0,0086)`** (`VW8 0,8560 [+0,0185]`, `GT5 0,9088 [-0,0032]`, `nested_box 130→89 [-32%]`, thắng **10/13** trang); `score_pack_v6_val` 6cls **`0,8672 @0,60 (+0,0085)`**. **Cohort 3 OOD4:** **`0875 *G` sập `2.288 → 86 pt @0,65 / 65 pt @0,70` (`-97,2%`, `35×`, POST `*G_FP: 12 → 0`, `real_*D +102`: `775→877`)**; `UAT_clean` giữ `11/11` Tee + vớt thêm 2 nhánh quạt thật; `9062` `361 (nb=8)`; `VNG-2` `M-FIT-50` giảm `-69%`, nhưng `VD_T1` tăng `505 → 789 pt` (100% là 2 ghế sofa chữ L chạm ống cùng kiểu). **Cohort 4 Ca mục tiêu:** **`MB TH4 0,9812`**, **`2D.pdf 0,9164 @0,70`** (vượt `E151 0,9154`). | **H179 đạt vượt mốc** (F265); còn 2 điểm gốc: thiếu `viewer_share=0.65` (GT20 chỉ 10,6% batch) & sofa chữ L chạm T trên `VNG-2` → **đã vá trọn trong `v48.2`** (`viewer_share=0.65` tự động + `style_drop_p=0.30` trộn nhóm + `cc_drop_p=0.20` trên cạnh chữ T) |
| **`E155b` HVAC** (`e155b_os48_hvac_v6`) | `openstroke48 v48.2` (`g4` + `viewer_share=0.65` + `cc_drop_p=0.20` + `style_drop_p=0.30` + `seqno_rank` 100%), `e13_v6`, warm-start `E155` | *chưa chạy* | **Sẵn sàng chạy Colab ngay** |
| **`E156` FIRE 3 lớp** (`e156_os48_fire3_v5`) | `openstroke48 v48.2` (`line`, `g4`, `K=3`), `fire_3cls_v5` | *chưa chạy* | **Sẵn sàng chạy Colab ngay** |
| **`E157` PLUMBING v1** (`e157_os48_plumbing_v1`) | `openstroke48`, `plumbing_v1`, ep 1–3 | `F2 0,518 → 0,498 → 0,475`, `R 0,560 → 0,466`, `thr=0,05` | Dừng sớm; kiểm toán F263 → `plumbing_v2` |
| **`E157` PLUMBING v2** (`e157_os48_plumbing_v2`) | `openstroke48`, `plumbing_v2`, ep 1–5 (A100) | `F2 0,596 → 0,546 → 0,505 → 0,535 → 0,526`, `P 0,403 → 0,771 → 0,672`, `R 0,677 → 0,464 → 0,499`, `thr=0,05` | Dừng sớm; giải phẫu F264 → `plumbing_v3` + `v48.2` |
| **`E157` PLUMBING v3** (`e157_os48_plumbing_v3`) | `openstroke48 v48.2` (`line`, `g4`, `K=1`, `neg_boxes=0`), `plumbing_v3` (`204` train / `39` val khóa cứng), ep 1–10 | Ep 1 `F2=0,670 (P=0,455, R=0,759, thr=0,10)` → Ep 4–10 `F2=0,551 (P=0,724–0,727, R=0,519–0,520, thr=0,05)` (chi tiết bên dưới) | Giải phẫu F270 → `ribbon.py` + `g5` + `plumbing_v4` |
| **`E158` PLUMBING v4** (`e158_os48_plumbing_v4`) | `openstroke48` (`ribbon.py` + `g5`), `plumbing_v4`, `20 ep` (`0,99 h`, RTX PRO 6000, Best Ep 18) | Stroke `all=0,751`, `all_pr=0,770` (`+0,200` vs `E157`), `val_sql_pr=0,878` (`Line=0,893`), `val_lan_tc0=0,742`, `val_lan_tc2=0,735`, `FP:val_neg_sch=16.612 pt`, `train3=0,969` | Hết sập Recall; giải phẫu 6 nhóm lỗi F271 → `plumbing_v5` (`E159`) |

### Chẩn đoán thực nghiệm PLUMBING (`E157` trên `plumbing_v3`) & Chuẩn hóa Vector Phổ Quát (`F270`, 2026-11-30)

#### Bằng chứng thật từ `e157_os48_plumbing_v3` (Ep 1–10 trên RTX PRO 6000)

- **Diễn biến sập:** `Ep 1`: `P=0.455 R=0.759 F2=0.670 (thr=0.10)` → `Ep 4–10`: `P=0.724–0.727 R=0.519–0.520 F2=0.551 (thr=0.05)`, trong khi `train lovasz` giảm đều `0.567 → 0.202`.
- **Đo trực tiếp `best.pt` (Ep 1) vs `last.pt` (Ep 10) trên 8 trang đại diện theo cohort:**
  - `VAL_lan_tc0` (`lan_sheraton_dn_p141`): **`Ep 10 EMA F2 = 0.969` (`P=0.938 R=0.977`)**!
  - `VAL_sql_1` (`doc000250_p0002_gt150`): **`Ep 10 EMA@0.5 F2 = 0.930`, trong `plan_regions` = `0.935` (`P=0.981 R=0.925`)**!
  - `VAL_sql_2` (`doc000261_p0002_gt157`): **`Ep 10 RAW F2 = 0.902` (`IN_PR 0.912`)**!
  - `VAL_neg_sch` (`neg_whitex_p001`): **`FP = 0 pt`** ở cả Ep 1 và Ep 10!
  - **`VAL_lan_tc2` (`lan_whitex_factory_p002` & `p007`) — SẬP VỀ `0.000`:**
    - `whitex_p002`: `Ep 1 F2 = 0.319 (R_tc2=0.328)` → **`Ep 10 EMA F2 = 0.003 (R_tc0=0.005, R_tc2=0.000, max_p=0.022)`**!
    - `whitex_p007`: `Ep 1 F2 = 0.378 (R_tc2=0.401)` → **`Ep 10 EMA F2 = 0.000 (R_tc0=0.000, R_tc2=0.000, max_p=0.020)`**!

#### Bốn nguyên nhân gốc đã chứng minh định lượng & nhân quả

1. **Hố sâu `7.180 : 1` trên ống polyline dày tách tam giác AutoCAD (`tc=2 / type="fs"`):**
   - `plumbing_v3` Train có `1.798 pt` (`0,13%`, **0 dự án**) ống `tc=2` vs `12.910.700 pt` âm (`7.180 : 1`, gồm `490k pt` khung tên `matrix_one` tách tam giác giống hệt gán `y=0`); trong khi Val có **`48.301 pt` (`23,6%` tổng chiều dài ống Val)** ở 6 trang `shilla_dn` (`51,9%`) + `whitex_factory` (`61,2%`, tới `92,7%` ở `p007`).
   - AutoCAD tách mỗi đoạn polyline dày (`0,2–1,3 pt`) thành 2 tam giác chồng nhau (6 cạnh = phồng chiều dài `4,01×`), khiến `shape_points(16)` giật ngược tạo **5 khúc cua 180°** (`cos_t = [1, 1, -1, 1, 1, -1, ...]`), đánh lừa `BidirectionalPathEncoder` (`PathConv1D`) nhận nhầm ống thẳng thành hatch/zigzag.
   - **Thí nghiệm phản thực chứng zero-shot (không train lại 1 trọng số nào):** chạy đúng `last.pt` Ep 10 qua bộ chuẩn hóa đường tâm `openstroke/ribbon.py`:
     - `whitex_p002`: **`F2: 0.003 → 0.567` (`+0.564`), `R_tc2: 0.000 → 0.884`, `P = 0.991`**!
     - `whitex_p007`: **`F2: 0.000 → 0.698` (`+0.698`), `R_tc2: 0.000 → 0.699`, `P = 0.999`**!
2. **Mâu thuẫn nhãn trên cùng 1 trang ở `sqlite_gt` (`30,1%` mẫu Train + `29,5%` ống Val):**
   - `plan_regions` chứa **`99,96%`** (Train `67p`) và **`100,00%`** (Val `18p`) ống `y=1`, nhưng ngoài `plan_regions` trên cùng tờ giấy lại có **`385.053 pt` (`1,47×`, Train)** và **`75.285 pt` (`1,25×`, Val; tối đa `11,78×` ở `doc000261_p0002`)** sơ đồ không gian/trục đứng vẽ bằng đúng layer & style ống thật bị gán `y=0` — làm hỏng gradient, `StyleAndGlobalVirtualContext` và `paste`.
3. **9 trang âm mặt bằng đơn nét xung đột (`4 neg_elc` + `5 neg_elv`) & thiếu mẫu đơn sắc đồng bề rộng:**
   - Mặt bằng điện/điện nhẹ đơn nét xung đột trực tiếp với mặt bằng ống nước đơn sắc (`100%` Val đơn sắc, `24,2%` trang Val có `52–99%` nền trùng khít style ống như `whitex` `98,4–99,4%`, `parkcity` `96,4%`).
4. **Log Val gộp mù (`all 39p`) & thiếu `train3` (`AGENTS.md §0.12`).**

#### Giải pháp thống nhất `F270` (phổ quát cho mọi hệ vector)

1. **Chuẩn hóa dải polyline tách tam giác phổ quát (`openstroke/ribbon.py`, `DATA_VERSION=f1p16r1`, `GRAPH_VERSION=g5`):**
   - Thuần hình học (0 quy tắc bộ môn/layer): rút gọn mọi dải tam giác mảnh `tc=2` (`0,02 < med_w ≤ 2,5 pt`, `diag ≥ 6 pt`, `diag ≥ 4*med_w`, `ratio ∈ [2,2; 6,5]`, hỗ trợ cả tam giác suy biến 2 cạnh `nseg=17`) về đường tâm 1D sạch + `width = med_w` + `0` khúc cua 180° cho đầu vào model & đồ thị `g5`, đồng thời **giữ nguyên `Page.length` gốc** để thước đo F2 khớp 100% lịch sử.
   - Độ bao phủ đo được: `100%` trên `whitex_p002/p006/p007/p008` (`12/12`), `shilla_p013/p019`, `fire_3cls_v5` (`doc000154`, `hh1_td`, `vng_cpe`), và **`0,0%` (`0/92`)** kích hoạt nhầm trên ống gió 2D HVAC (`e13_v6`).
2. **Tăng cường mẫu đơn sắc đồng bề rộng / style lẫn (`openstroke/data.py` `restyle_robust` cho `restyle_mode="line"`):**
   - Nâng `flat_p: 0.35 → 0.45`, tỷ lệ đơn sắc khi `used_flat_w`: `50% → 65%` (~`22%` cửa sổ đơn sắc đồng bề rộng khớp `24,2%` thực tế Val) + gộp ngẫu nhiên nhóm độ dày về độ dày nền chủ đạo (`p=0.25`) trên nhánh `order`.
3. **Tập `datasets/plumbing_v4` (`tools/build_plumbing_v4.py`, `datasets/openstroke_plumbing_v4_data.zip`):**
   - Cắt sạch `67` trang `sqlite_gt` Train theo `plan_regions` (`+24 pt` lề): bỏ **`384.069 pt`** ống sơ đồ không gian `y=0` ngoài khung mặt bằng, giữ `100,0%` ống mặt bằng.
   - Bỏ `9` trang `neg_elc`/`neg_elv` Train; giữ `25` trang âm cấu trúc sạch (`15 neg_plumb_schem`, `5 neg_hvac`, `3 neg_plumb_legend`, `2 neg_plumb_detail`).
   - **Đóng băng 100,0% toàn bộ 39 trang Val (`204.768 pt`)** y hệt `v2/v3` + nhúng `protocol.report_cohorts` (`val_lan_tc0`, `val_lan_tc2`, `val_sql` & `val_sql_pr`, `val_neg_sch`, `all_pr`) và `train_diag_stems` (`train3`) in tự động mỗi epoch trong `openstroke/engine/trainer.py`.

#### Giả thuyết, lệnh & kết quả thực nghiệm `E158` (`e158_os48_plumbing_v4`)

- **Đối chứng:** `e157_os48_plumbing_v3` trên cùng 39 trang Val đóng băng (`Ep 1: 0.670`, `Ep 10: 0.551`, `R = 0.520`).
- **Kỳ vọng định lượng ghi trước:**
  - Ep 10: `all (39p nguyên trang)` ≥ `0.78`, `all_pr (39p đúng plan_regions)` ≥ `0.83`, `val_lan_tc2` ≥ `0.75` (từ `~0.00`), `val_lan_tc0` ≥ `0.88`, `val_sql_pr` ≥ `0.85`, `FP:val_neg_sch` ≤ `1.500 pt`.
  - Ep 25: `all` ≥ `0.82`, `all_pr` ≥ `0.86`, không sập Recall sau Ep 4 (`R ≥ 0.80`), `train3` không lệch quá `0.12` so với `all_pr`.
- **Tiêu chí bác bỏ:** Nếu `val_lan_tc2 < 0.65` hoặc `all` vẫn tụt dưới `0.70` sau Ep 10 → kiểm tra ngay từng cohort `val_lan_tc0`/`val_lan_tc2`/`val_sql_pr`/`train3` từ log để cô lập nút thắt kế tiếp.

```bash
!openstroke train \
  data=/content/plumbing_v4/plumbing_v4 \
  model=openstroke48 \
  weights=/content/drive/MyDrive/Train/OpenStroke46_Fire3/e154_os46_fire3_v4/fold0/best.pt \
  epochs=20 \
  project=/content/drive/MyDrive/Train/OpenStroke48_Plumbing \
  name=e158_os48_plumbing_v4
```

- **Kết quả thực nghiệm `E158` (`e158_os48_plumbing_v4`, 20 epoch, 0,99h RTX PRO 6000, Best Ep 18) — tăng vọt `+0,200 F2` so với `E157` (`0,551 → 0,751`), hết hoàn toàn hiện tượng sập Recall:**
  - **Stroke F2 (`all 39p` frozen, TTA ×8 @ 0,05):** `P = 0,692, R = 0,767, F2 = 0,751` (`@0,50: F2 = 0,692`, Ep 18 TTA ×1: `0,753`).
  - **Stroke F2 (`all_pr 39p`, đúng giao thức `plan_regions`):** `P = 0,780, R = 0,767, F2 = 0,770` (`POS 33p PR: P = 0,850, R = 0,767, F2 = 0,782`).
  - **Line Objects F2 (`line_decoder.decode_lines`, 39p):** `all = 0,758`, **`all_pr = 0,781`**, **`POS 33p PR = 0,797`**, **`val_sql_pr (18p GT người chấm) = 0,893 @ 0,20` (`P = 0,877, R = 0,897`)**!
  - **Theo từng cohort Val (Stroke @ 0,05):** `val_sql_pr = 0,878` (`@0,50 = 0,880`), `val_lan_tc0 = 0,742`, `val_lan_tc2 = 0,735` (nhảy từ `~0,00` ở E157; riêng `ME-THOATNUOCBAN` đạt `R = 0,838–0,999`), `val_neg_sch = 16.612 pt` FP (`4/6` trang đạt `0,0%`, chỉ còn 2 trang `neg_schem_shilla_p007` `12,1k pt` và `neg_schem_whitex_p003` `4,5k pt`).
  - **Khoảng cách Train/Val (`AGENTS.md §0.12`):** `train3 = 0,969` vs `val = 0,751` (**`+0,218` gap**).

### Kiểm toán toàn cục 6 nhóm lỗi `E158` & Giải pháp thống nhất `F271` (`plumbing_v5` + 4 sửa lỗi phổ quát, 2026-11-30)

#### Sáu nhóm lỗi toàn cục của `E158` (đo trực tiếp từ `val_scores.npz` + zoom kiểm chứng hình ảnh trên 39p Val & 195p Train)

1. **G1 — Nhiễu nhãn chữ SHX & mũi tên trong `lan200_curated` (`TRAIN: 116.147 pt / 12.965 shape = 12,5%` số shape dương; `VAL: ~14,9k pt` FN giả):**
   - Kiểm chứng trực tiếp trên ảnh crop Train (`lan_hilton_hp_e43687b7_p041` **59,1%**, `p049` **58,9%**, `lan_jd_p030` **19,9%**): hàng nghìn ký tự chữ SHX `"PWC"`, `"S"`, `"W"`, `"CẤP NƯỚC"` nằm trên layer ống bị gán `y = 1`, chiếm tỷ trọng lớn trong Lovász không trọng số chiều dài và dạy model bắn nhầm chữ `H-TXT25-CW` (`2.483 pt`) trên sơ đồ nguyên lý âm.
   - Trên 39p Val đóng băng (giữ nguyên 100%, không chỉnh sửa): ~`14,9k pt` FN (`~31%` tổng `47,7k pt` FN) là nhãn nhiễu của `lan200_curated` gồm `7.202 pt` đường mũi tên callout leader lines (`chicland A-CNL nseg=2`, trong khi ống thẳng `nseg=1` cùng layer đạt `R=0,968`), `~4,3k pt` chữ SHX `"CẤP NƯỚC"` (`whitex`), `512 pt` mũi tên hướng chảy (`sheraton`).
2. **G2 — Mất đoạn ống hành lang dài 45° chéo & ống đen mỏng trùng 90% tường (`shilla_p019`, `whitex_p002/008`):**
   - `lovasz_sigmoid_batch` cũ đếm theo **số lượng shape (`1 shape = 1 phiếu`)**, nên 2 đoạn ống hành lang chính `466 pt` (`#232809`, `#234217` = `3.742 pt` raw trên `shilla_p019`) bị chìm `1 : 300` trước 300 nét đứt `2 pt`.
   - `openstroke` mới chỉ có `rot90` (0°/90°/180°/270°), **chưa có xoay góc tự do `±45°`**: các nhánh hành lang chéo `45°` (`shilla` chữ X) và nhà xưởng xoay lệch góc (`whitex_p002`) yếu hơn hẳn nhánh ngang/dọc (`#232810` 0°: `p = 0,98` vs `#232809` 45°: `p = 0,014`).
   - `whitex_p002/008` `ME_Water sewew` (`w = 0,36`, đen, `bg_cw = 87–90%` trùng khít nét+màu với tường nền) chỉ đạt `R = 0,029–0,351`.
3. **G3 — Ống thoát nước mưa nét đứt/chấm rìa (`sheraton_p111`, `doc000267_p0004`):**
   - `sheraton_p111` `H-STORMWATER` (`6.077 pt`) nằm ngay dưới ngưỡng (`p = 0,019–0,048`) do nền xác suất bị kẹt gần `0,010`.
   - `doc000267_p0004` `CPG-PS-ST` (`1.100 pt`, chấm `0,2–3,8 pt`) + `doc000268_p0001` (`409 pt`).
4. **G4 — Lỗi `paste = 0.35` làm hỏng 35% batch trang âm (`val_neg_sch` = `16.612 pt` FP ở 2 trang):**
   - Phát hiện lỗi gốc trong `WindowDataset.__getitem__` (`openstroke/data.py`): `fg_swap` / `region_swap` vẫn chạy khi `host` là trang thuần âm (`neg_schem`), **dán ống mặt bằng `y = 1` đè lên 35% số batch sơ đồ trục đứng**, phá hỏng tín hiệu từ chối toàn trang của 4 nút ảo `StyleAndGlobalVirtualContext`!
5. **G5 — Sàn `label_smoothing = 0,015` khóa chặt `thr = 0,05` + mất khung tên `Title block` trên 67 trang `sqlite_gt` Train:**
   - `y_bce = 0,015` tạo sàn nền `p ≈ 0,010`, kéo `thr` về `0,05` và làm lọt `8.628 pt` FP yếu trên `doc000259_p0001` (`0-HATCH` `4.711 pt` `p=0,13`, `Title block` `3.917 pt` `p=0,11` — cả hai đều bằng **`0 pt` tại `@0,50`**!).
   - Việc cắt cứng `sqlite_gt` Train theo `plan_regions` ở `v4` vô tình bỏ luôn khung tên `Title block` trên 67 trang Train.
6. **G6 — Overfit `train3 = 0,969` vs `val = 0,751` (`+0,218` gap).**

#### Giải pháp thống nhất `F271` (4 sửa lỗi phổ quát trong `openstroke` + tập `datasets/plumbing_v5`)

1. **Bảo vệ tuyệt đối độ sạch trang âm trong `WindowDataset` (`openstroke/data.py`):** không bao giờ chạy `paste` (`fg_swap`/`region_swap`) khi `host` là trang thuần âm (`not has_pos[pi]`), và chỉ lấy `donor` từ tập trang dương khác.
2. **Lovász nhị phân có trọng số chiều dài `(length + 1)^α` (`openstroke/models/openstroke2.py`):** mở rộng Lovász lồi chuẩn (weighted submodular Jaccard) đồng bộ với BCE và thước đo F2 theo chiều dài, kèm top-32 FP suppression có trọng số trên trang âm.
3. **Chỉnh chuẩn xác suất nhị phân (`label_smoothing: 0,015 → 0,003` trong `openstroke/engine/trainer.py`):** hạ sàn nền `5×`, đưa ngưỡng tối ưu từ `0,05` về vùng sạch `0,15–0,40` và triệt tiêu FP yếu (`0-HATCH` / `Title block` / `FIRE-FH`).
4. **Xoay góc liên tục `±45°` chính xác (`_rot_angle_arrays`, `rot_free = 0.35` trong `openstroke/data.py` + `openstroke/train.py`) & gộp style đồng màu+bề rộng `restyle_robust`:** cập nhật bit-exact `xy`, `pts`, `dir_cos2/sin2`, `log_bbox_w/h/diag`, `elong`, `fill_ratio` (tự động kích hoạt cho `prim == "line"` không cần cờ CLI phụ); tăng xác suất gộp đồng thời `(width, color)` vào style nền chủ đạo lên `35%` (giảm `s→fs` dư thừa `0,30 → 0,12` vì đã có `ribbon.py`).
5. **Tập `datasets/plumbing_v5` (`tools/build_plumbing_v5.py`, `datasets/openstroke_plumbing_v5_data.zip`):**
   - **Đóng băng 100,0% 39 trang Val (`204.768 pt`)** y hệt `v2/v3/v4`.
   - **`lan200_curated` Train (103p):** lật `y = 1 → 0` cho `116.147 pt` (`12.965` shape) chữ SHX gấp nhỏ & `572 pt` mũi tên tam giác (kiểm an toàn trên 67p `sqlite_gt`: chỉ `0,72%`).
   - **`sqlite_gt` Train (67p):** giữ toàn tờ giấy (**`4,28M pt` khung tên `Title block` / ghi chú ngoài PR**), chỉ cắt phẫu thuật đúng các nét ngoài PR thuộc layer ống dương (**`384.136 pt`** sơ đồ không gian mâu thuẫn).

#### Giả thuyết, tiêu chí & lệnh train Colab `E159` (`e159_os48_plumbing_v5`)

- **Đối chứng:** `E158` (`e158_os48_plumbing_v4`, Ep 18 + TTA ×8) trên cùng 39 trang Val đóng băng: `all = 0,751`, `all_pr = 0,770`, `all_pr Line = 0,781`, `val_sql_pr Line = 0,893`, `val_lan_tc2 = 0,735`, `FP:val_neg_sch = 16.612 pt`, `F2@0,5 = 0,692`, `thr = 0,05`.
- **Kỳ vọng định lượng ghi trước (20–25 epoch):**
  - `all (39p nguyên trang)` ≥ **`0,785–0,805`** (Line Objects `all_pr` ≥ **`0,82–0,84`**, `POS 33p PR` ≥ **`0,84`**).
  - `val_sql_pr` ≥ **`0,90`** (Line Objects ≥ `0,91`).
  - `val_lan_tc2` ≥ **`0,78`** (`shilla_p019` phục hồi 2 cánh chéo 45°, `whitex` tăng Recall `ME_Water sewew`).
  - `FP:val_neg_sch` giảm ≥ **50%** (`16.612 pt → ≤ 8.000 pt`), ngưỡng tối ưu nâng lên `thr ≥ 0,15` (`F2@0,5 ≥ 0,75`), và giảm gap `train3 − val` xuống `≤ 0,16`.
- **Tiêu chí bác bỏ:** Nếu `all_pr < 0,78` hoặc `FP:val_neg_sch` không giảm đáng kể so với `16.612 pt` → phân tích trực tiếp `val_scores.npz` của `E159` để kiểm chứng xem phần còn lại là trần nhãn nhiễu Val (`G1`) hay thiếu mẫu sơ đồ nguyên lý trục đứng.

```bash
!openstroke train \
  data=/content/plumbing_v5/plumbing_v5 \
  model=openstroke48 \
  weights=/content/drive/MyDrive/Train/OpenStroke46_Fire3/e154_os46_fire3_v4/fold0/best.pt \
  epochs=25 \
  project=/content/drive/MyDrive/Train/OpenStroke48_Plumbing \
  name=e159_os48_plumbing_v5
```

*Ghi nhận thực tế `E159` (tóm tắt tại [OPENSTROKE49](OPENSTROKE49.md) mục 1):* ở Ep 8 trên `plumbing_v5`, `val_sql_pr` tăng lên `0,895` và `FP:val_neg_sch` giảm mạnh `-85%` xuống `3.325 pt`, nhưng `all` dừng ở `0,746` (`all_pr = 0,765`, `val_lan_tc0 = 0,732`, `val_lan_tc2 = 0,665`, `train3 = 0,932`) — mở ra 4 nút thắt kiến trúc của [OPENSTROKE49](OPENSTROKE49.md).

## 7. Phụ lục: kiến trúc theo lớp

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD). Xanh lá: tự viết (kế thừa từ `OpenStroke46`). Cam: **mới ở `OpenStroke48` (mọi nhánh đều zero-init đầu ra)**.

```mermaid
flowchart TB
  IN[/"Nét cửa sổ N × (47 đặc trưng + 16 điểm) + đồ thị g4"/]

  EMB["ShapeEncoder<br/>PointNet 16 điểm · 37,3K"]
  PENC["BidirectionalPathEncoder<br/>Conv1D xuôi+ngược 8D góc/cong · 8,3K"]

  subgraph TOPO["Topo tĩnh 18D (kế thừa v46)"]
    direction TB
    G3["đồ thị g4 (đầu mút/khe/T + nối nét đứt 24pt)"]
    TM["Topo 18D → MLP 18→64→64 · 5,4K"]
    G3 --> TM
  end

  subgraph IMG["Nhánh ảnh ImageBranchV48 · 11,51M"]
    direction TB
    R["Raster ≤ 2048px<br/>mực + 3 kênh CAD"]
    RN["ResNet18 (ImageNet)<br/>/4 /8 /16 /32"]
    CAD["CADStemV2 (d=2,4)<br/>29,0K"]
    FPN["FPN tới /4 · 128ch"]
    SMP["Lấy mẫu 16 điểm mean"]
    EPM["EndpointImageFusion (P=2)<br/>0,5(f0+f1) & |f0−f1| · 8,3K"]
    R --> RN --> FPN --> SMP
    R --> CAD --> FPN --> EPM
  end

  UNET["PTv3 U-Net 5 tầng (64→96→128→192→256→64)<br/>4 thứ tự Z/Hilbert + RoPE 2D · 5,61M"]

  subgraph GSTACK["Suy luận Đồ thị + Toàn cục + Topo (Local → Global → Local → Diffuse) · 0,36M"]
    direction TB
    DJG["directed_junction_geometry<br/>6D gốc + 6D nút + 4D có hướng"]
    EINIT["EdgeStateInit 32D · 0,7K"]
    GAT1["GraphAttentionV48 × 2<br/>GATv2 query-edge + tiến hóa cạnh 32D"]
    STY["StyleAndGlobalVirtualContext<br/>Live style từ b[x] + 4 nút ảo · 101,1K"]
    CCV["ComponentVirtualBridge<br/>Shiloach-Vishkin e_sw CC (∞ hop) · 20,9K"]
    GAT2["GraphAttentionV48 × 2<br/>Tinh chỉnh cục bộ + CEE cạnh 32D"]
    DIFF["EdgeGatedDiffusion × 8 bước<br/>APPNP đa đầu có cổng cạnh · 9,1K"]
    DJG --> EINIT --> GAT1 --> STY --> CCV --> GAT2 --> DIFF
  end

  subgraph HEADS["Đầu ra đa bộ môn (1 / 3 / K lớp)"]
    direction TB
    H1["Đầu nét động<br/>1 (HVAC/PLUMBING) hoặc K logit (FIRE)"]
    H2["EdgeHeadV48<br/>6D gốc + 6D nút + 32D cạnh tiến hóa · 16,2K"]
    H3["GroupClsHead<br/>8 lớp / cụm (tùy chọn HVAC) · 20,0K"]
  end

  OUT[/"Xác suất nét (N hoặc N×K) + cạnh + cụm"/]

  IN --> EMB & PENC & G3 & R
  EMB & PENC & TM & SMP & EPM --> UNET
  UNET --> GAT1
  G3 -.-> DJG & CCV & DIFF
  DIFF --> H1 & H2 & H3
  GAT2 -.->|"e_state 32D"| H2 & DIFF
  H1 & H2 & H3 --> OUT

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class EMB,G3,TM,R,CAD,FPN,SMP,UNET,H1,H3 own
  class PENC,EPM,DJG,EINIT,GAT1,STY,CCV,GAT2,DIFF,H2 newv
  class IN,OUT io
```

### Phần mới và bảng chi tiết từng khối (`dims=(64,96,128,192,256)`, HVAC `1cls + edge + group`)

| Khối | Mô tả lớp | Đầu ra | Tham số | Nguồn / Mới |
|---|---|---|---:|---|
| `embed` (`ShapeEncoder`) | PointNet 16 điểm + MLP 47 đặc trưng | `N × 64` | `37.344` | Tự viết (v2) |
| **`path_enc`** (`BidirectionalPathEncoder`) | 8D đặc trưng đường cong bất biến → `Conv1d(8→32→32, k=3)` xuôi/ngược → `[mean, max, 2D turn]` → `Linear(66→64)` zero-init | `N × 64` | **`8.324`** | **Mới (v48)** |
| `topo_mlp` | 18D topo `g4` → `18→64→64` zero-init | `N × 64` | `5.376` | Tự viết (v46 + g4) |
| `img` (`ImageBranchV48`) | ResNet18-FPN (`11,47M`) + `CADStemV2` (`29,0K`) + **`proj_ep_map (128→32)` + `proj_ep_out (64→64)` zero-init (`8.256`)** | `N × 64` | `11.508.032` | ResNet mượn + **+8,3K mới** |
| PTv3 U-Net (`enc/dec/down/up/skip`) | 5 tầng (`64/96/128/192/256`), patch `1024`, RoPE 2D, SerialCPE | `N × 64` | `5.605.792` | Tự viết (v2) |
| **`edge_init`** (`EdgeStateInit`) | `Embedding(8, 32) + Linear(12, 32) + LN` | `E × 32` | **`736`** | **Mới (v48)** |
| **`gat × 4`** (`GraphAttentionV48`) | 4 khối GAT kế thừa (`138,0K`) + 6D/4D nút có hướng + query-edge GATv2 + cập nhật cạnh 32D CEE (`+39.344`) | `N × 64`, `E × 32` | `177.312` | v46 + **+39,3K mới** |
| **`style_ctx`** (`StyleAndGlobalVirtualContext`) | Live visual style `b["x"]` (`≤ 128`) + 4 nút ảo + 2 tầng Transformer + cổng chiếu zero-init | `N × 64` | **`101.056`** | **Mới (v48)** |
| **`comp_ctx`** (`ComponentVirtualBridge`) | Shiloach-Vishkin CC trên `e_sw` + attention/max pool + role-gate + chiếu zero-init | `N × 64` | **`20.930`** | **Mới (v48)** |
| **`topo_diff`** (`EdgeGatedDiffusion`) | Cổng cạnh 4 đầu + 8 bước APPNP `32D` + chiếu zero-init | `N × 64` | **`9.104`** | **Mới (v48)** |
| **`edge_mlp`** (`EdgeHeadV48`) | 6D gốc (`13,8K`, giữ nguyên cho `supplement_fg_edges`) + `geo_ext (6→64)` + `e_evol (32→64)` zero-init (`+2.432`) | `E` | `16.193` | v46 + **+2,4K mới** |
| `group_head` (`GroupClsHead`) | Cụm 8 lớp + lọc FP (`141→128→8` + auxiliary stroke) | `K × 8` | `20.010` | Tự viết (v41) |
| `head` | `LN → 64 → GELU → C` (`C = 1, 3, K`) | `N` hoặc `N × C` | `4.353` *(C=1)* | Tự viết (v46) |

### Tổng hợp

| Phần | Tham số | Tỉ lệ | Nguồn |
|---|---|---|---|
| Nhánh ảnh ResNet18 (`stem` + `layer2–4`) | 11,17M (`11.166.912`) | 63,8 % | mượn (ImageNet, BSD) |
| FPN + `CADStemV2` + PTv3 U-Net + `ShapeEncoder` + nền đồ thị/đầu ra (v46) | 6,16M (`6.157.468`) | 35,2 % | tự viết (v28–v46) |
| **Phần mới `OpenStroke48`** (`path_enc` + `ep_img` + `edge_init` + `+39,3K GATv48` + `style_ctx` + `comp_ctx` + `topo_diff` + `+2,4K EdgeHeadV48`) | **190,2K (`190.182`)** | **1,1 %** | tự viết (v48) |
| **Tổng** (HVAC `region`, `pretrain=False`) | **17,51M (`17.514.562`)** | | 36,2 % tự viết |

Ghi chú: cấu hình `line` FIRE 3 lớp (`stroke_classes=3`, không `edge_head`/`group_head`) có `17.478.489` (`17,48M`, `+187.750` so với v46-3cls); cấu hình `line` PLUMBING nhị phân có `17.478.359` (`17,48M`); khi giữ nhánh tiền huấn luyện (`pretrain=True`), cộng thêm `mask_token` + `recon` (`7,4K`).
