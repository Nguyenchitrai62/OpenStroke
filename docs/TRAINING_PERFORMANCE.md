# Tối ưu runtime training vector — P1 / F94

Ngày 2026-11-11. Ưu tiên user: tối ưu training trước, giữ độ chính xác và kiến trúc.
Bản phát hành này không đưa các nguyên mẫu tăng tốc val/CPU infer vào main.

## Vì sao khoảng 50 trang vẫn mất 3 phút/epoch?

43 trang train thành 6.096 tile; max_iters190 và batch32 xử lý khoảng 6.080 tile mỗi epoch, nbs64 hướng tới 2 batch/update, khoảng95 update/epoch sau warmup.
Mỗi tile tối đa 8.192 nét. Transformer và kNN phụ thuộc số nét, không chỉ số ảnh PDF. Batch nhiều tile thưa vẫn bị padding theo tile dày nhất.
3 phút/190 batch tương đương khoảng 0,95s/batch; cần timing thật để biết chi phí chính, không suy ra nút thắt chỉ từ số trang.

## Đã tối ưu

1. Bucket token **trong chính batch hiện tại**, theo số nét thực sau augmentation/cap. Đủ mọi nét hợp lệ, cùng thứ tự attention, drawing token và mask. Chỉ bỏ tính attention trên padding không được dùng. Không đổi shuffle/batch/sampler/augmentation.
2. Metadata CPU của số nét/GT giúp tránh nhiều bool/nonzero đồng bộ GPU. Balanced BCE và soft-F2 dùng cùng tổng/mẫu số, thực hiện tensor trên GPU. Membership giữ đúng grad=None khi head không có đóng góp, để AdamW không decay nhầm trọng số.
3. Cache vector NPZ đã giải nén, tối đa 64 MiB buffer/worker. Mọi mẫu nhận bản sao riêng trước augmentation/remap inst; không cache kết quả ngẫu nhiên. `OPENSTROKE_TRAIN_VECTOR_CACHE_MB=0` tắt cache để đối chiếu.
4. Bộ đệm chuyển vector/mask được cấp pinned memory. Console chỉ đọc scalar CUDA lúc thật sự cập nhật dòng, thay vì đồng bộ mỗi batch rồi bỏ dòng do throttling.
5. Timing lấy 5 batch có sẵn từ batch6 của epoch đầu, dùng CUDA events và đọc sau epoch; không thêm batch. `timing_steps=0` tắt. Model forward bao gồm cả vector losses trong kiến trúc hiện tại, vì vậy cột `forward_vector` không chỉ riêng CNN.

Tham khảo **OpenOBB F112–F115** (repo chỉ đọc): batching để giảm GPU sync, cache decode, compile đúng vùng thân và async checkpoint.
OpenStroke đã có batched dense assignment, frozen-BN kernel, compile encode/heads, persistent workers, prefetch và checkpoint nền; không thêm lại hoặc đổi EMA cache từng gây lỗi.

## Bảo toàn model

Giữ nguyên state_dict keys/shapes, số tầng/kênh/head, loss/mục tiêu, precision, LR/warmup/EMA, batch/nbs, 190 batch/epoch, dữ liệu/fold, token cap8192, kNN k8/radius160 và metric native/cohort/confidence.
Dropout của vector Transformer vốn bằng0; grouping không thay RNG. Không dùng kNN xấp xỉ hoặc cắt bớt nét/thông tin.
Forward/gradient padding và reduction khác cách thực thi floating point, kiểm ở rtol1e-5/atol2e-6. Không claim training bit-exact đến mọi bit.
Đường val trên checkpoint cố định giữ nguyên trong bản này; inference/app cũng giữ đường đang phát hành.
`legacy_vector_padding=True` dùng để đối chiếu riêng padding cũ, không thay weights/shape. Không cần bật khi train bình thường.

## Log và cách dùng

Cài lại main, giữ nguyên lệnh v12 native. Runtime tối ưu bật mặc định; không phải upload lại dataset.
Có thể resume checkpoint last.pt đã lưu, recipe/optimizer vẫn lấy từ run cũ.

Sau epoch đầu có dòng `[train timing] ms/batch` với transfer/forward_vector/criterion/backward/optimizer.
Mỗi epoch có `data wait`, train seconds, `attention pair work saved` và thời gian val; CSV lưu các cột tương ứng.
`attention pair work saved` là lượng phép tính attention trên padding đã tránh được, **không phải phần trăm tăng tốc cả model**.
Giờ compile lần đầu không đại diện steady-state; so sánh cùng GPU, batch, dataset và các epoch đã warmup.

## Kiểm chứng

68 test OBB pass, 2 skip sau rebase E93; 11 test runtime pass sau sửa fallback metric legacy cuối cùng trong worktree phát hành (các test cần GPU/train thật hoặc dataset local không có ở source).
Có reference loss 3976da0: đối chiếu giá trị/gradient, positive/negative/empty gate, trạng thái grad=None, cache không rò augmentation,
console không gọi scalar formatter khi không in, timer không đổi RNG. Bucket giữ cùng state_dict và toàn bộ valid token.
Chưa đo tốc độ hoặc accuracy train thực trên GPU. Kỳ vọng thực nghiệm: median steady-state batch nhanh hơn >=15%; nếu <5%, dùng timing để chọn nút thắt tiếp theo. Không đổi tiêu chí accuracy hay recipe để đạt tốc độ.

Main đồng thời có OpenStroke13/E93 (11aef87). Đã giữ nguyên graph_decode/seeded, graph_edge_pos_weight, graph_pool và các đường chấm mới khi ghép tối ưu training; không đưa prototype val/infer của phiên tối ưu này vào main.

---

# Bớt VRAM và chạy được fp16 — F385 (2026-12-25, `openstroke69-poly`, chưa đo trên GPU)

## Nguyên nhân tìm được

1. **Bản sao theo cạnh.** `z[j] * w` giữ `z[j]` cho lượt lan truyền ngược (một dòng mỗi liên kết), dù bảng nút `z` và chỉ số `j` đã có sẵn.
   `index_add_` còn giữ cả tensor nguồn chỉ để nhớ kích thước. Khối khuếch tán 8 bước giữ 1,1 GiB mỗi cửa sổ, mỗi khối GAT 0,67 GiB.
2. **MLP trên từng điểm, từng liên kết** giữ tensor rất rộng nhưng tính lại rất rẻ (bộ mã hoá điểm, đường nét, hành lang, liên kết).
3. **Một phép cộng dồn tràn fp16.** `SpatialRegionGateV65` cộng chiều dài nét của cả cửa sổ, vượt 65.504. Bộ tự chọn kiểu số thấy đầu ra hỏng nên bỏ fp16:
   T4 và RTX 20xx phải chạy toàn bộ model ở fp32 (log T4 ngày 23/12 chỉ có `fp32+NCHW`).

## Đã sửa

- `openstroke/models/lean.py`: các phép trên cạnh có lượt lan truyền ngược viết tay, giữ bảng nút và chỉ số rồi lấy lại khi cần; `light_recompute` cho các MLP nhỏ.
  Dùng trong `GraphAttentionV51`, `EdgeGatedDiffusion`, `Layer1EndpointBlock`, `Layer1AffinityNet`, `UnifiedObjectRefinerV69`, `ShapeEncoder`,
  `BidirectionalPathEncoder`, `CorridorContextV66`. `OPENSTROKE_LEAN=0` tắt để đối chiếu. Suy luận không đi đường này.
- Khối đầu mút: 4 lần đồng bộ GPU → CPU thay cho 16.
- `_sum_cells`: chỉ dưới fp16 thì cộng ở fp32. bf16 và fp32 không đổi.

## Số đo (CPU, cửa sổ train thật, trọng số E193, đủ loss của trainer)

| Cửa sổ | Chế độ | Bộ nhớ giữ cho lượt ngược | Thời gian lượt xuôi + ngược |
|---|---|---|---|
| 67.540 nét, 399.005 liên kết (bf16) | `0`, cũ → bước đầu của bản mới | 10,45 → 5,50 GiB | |
| 34.725 nét, 376.585 liên kết (fp32) | `0`, cũ | hết RAM (máy 32 GB) | |
| | `0`, mới | 7,44 GiB | 16,4 s |
| | `1`, cũ → mới | 7,93 → 5,36 GiB | 17,3 → 17,5 s |
| | `max`, cũ → mới | 1,93 → 0,87 GiB | 20,4 → 20,4 s |

- Logit và loss trùng tuyệt đối. Gradient lệch tương đối 0,8–1,1e-7, bằng mức lệch giữa hai lần chạy cùng một code cũ (0,8e-7).
- Suy luận 3 trang (45.023, 73.577, 146.656 nét): xác suất trùng tuyệt đối, thời gian trên CPU như cũ.
- fp16: cửa sổ trước đây ra đầu ra hỏng nay hữu hạn, giá trị lớn nhất trong model khoảng 400.

**Chưa đo**: tốc độ và VRAM đỉnh trên GPU, train trọn vẹn, điểm Val sau khi train. Ngưỡng tự chọn `grad_ckpt` / `micro_batch` theo VRAM **chưa hạ**, vì phải có
VRAM đỉnh thật; tới lúc đó GPU 16–48 GB vẫn chọn chế độ chậm như cũ trừ khi đặt `OPENSTROKE_GRAD_CKPT`.

## Đo trên GPU

    python tools/do_toc_do.py --out do_toc_do.json

Bộ đo dùng bản vẽ giả lập nên không cần dataset. Chạy ở bản này, rồi chép `tools/do_toc_do.py` và `tools/do_toc_do_config.json` sang bản cũ và chạy lại để so.
