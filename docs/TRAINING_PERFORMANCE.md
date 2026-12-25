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

# Nhanh hơn trên mọi GPU, giữ nguyên độ chính xác — F385 (2026-12-25, `openstroke69-poly`)

Đo trên Tesla T4 của Kaggle, trang thật của `e13_v13`, trọng số E191. Chưa đo trên G4, L40S, A100.

## Kết quả

| | 0.69.9 | Bản này |
|---|---|---|
| Trainer thật, một bước (4 cửa sổ), mỗi bản tự chọn thiết lập | 30,64 s (fp32) | 11,46 s (fp16) |
| Cùng fp16, chế độ nhanh nhất vừa 14,6 GB, một cửa sổ dày | 2,52 s, 12,6 GB | 2,10 s, 9,3 GB |
| Chế độ ít VRAM nhất (`max`) | 2,97 s, 5,45 GB | 2,85 s, 3,9 GB |
| Infer, một cửa sổ dày | 1,02 s, 2,91 GB | 0,89 s, 1,60 GB |
| Chế độ GPU nhiều VRAM dùng (`grad_ckpt=0`, `OPENSTROKE_LEAN=norm`), cửa sổ 40.000 nét, xen kẽ hai vòng | 1,38 / 1,46 s, 12,2 GB | 1,22 / 1,25 s, 12,1 GB |
| Infer cùng cửa sổ đó | 0,55 / 0,58 s, 1,82 GB | 0,51 / 0,52 s, 1,23 GB |
| Dựng khối đa giác, trang 843 object (CPU) | 3,66 s | 2,41 s |
| Dựng cache 15 trang (PC 16 luồng, 32 GB) | 72,5 s | 55,8 s |

Các dòng 2, 3, 4 ghép từ nhiều lượt trên những máy T4 khác nhau, lệch vài phần trăm là bình thường.

## Độ chính xác (13 trang Val, 1.888.994 nét, TTA ×1, E191)

| Kiểu số | F2 0.69.9 | F2 bản này | Nét đổi quyết định |
|---|---|---|---|
| fp32 | 0,95620 | 0,95620 | 0 |
| fp16 | hỏng, phải chạy lại fp32 | 0,95621 | 5 so với fp32 |
| bf16 | 0,95617 | 0,95598 | so với fp32: cũ 128, mới 46 |

bf16: lệch xác suất trung bình so với fp32 là 6,6e-5 (cũ) và 6,0e-5 (mới): chênh lệch F2 là nhiễu làm tròn. Ở ngưỡng 0,15 / 0,30 / 0,50 F2 của bf16 mới là 0,95413 / 0,95151 / 0,94608, cũ 0,95412 / 0,95133 / 0,94624. Khối đa giác và file cache trùng từng byte.
Loss 16 bước đầu của trainer trùng bản cũ tới 3 chữ số. Các số Val đo trên code cuối cùng.

**Train trọn 12 epoch bằng công thức E193** (T4, fp16, 4,89 giờ kể cả chấm cuối; E193 chạy G4, bf16):

| | E193 | Code mới |
|---|---|---|
| Điểm tổng hợp tốt nhất (chấm mỗi epoch, không TTA) | 0,9510 (epoch 8) | 0,9527 (epoch 7) |
| F2 nét, chấm cuối | 0,954 (TTA ×8) | 0,954 (không TTA) |
| POLY50 / POLY75, chấm cuối | 0,951 / 0,946 | 0,953 / 0,948 |

Mỗi bên một lần train nên chênh lệch này chỉ cho thấy code mới không kém hơn ở các điểm chính. Điểm ghép nét thành object thấp hơn ở cả 12 epoch
(trung bình epoch 7–12: strokes 0,859 so với 0,875, mx 0,903 so với 0,907). Không phải do code: cùng 4 cửa sổ tính cùng lúc như G4, gradient cũ và mới lệch 1,3e-6 (CPU, fp32, cửa sổ 4.096 nét).
Nhiều khả năng do T4 tính từng cửa sổ rồi cộng dồn (1×4): các loss cân bằng trong từng lượt tính, nên gradient khác hẳn (cos 0,55 ở phép thử đó). Có từ bản cũ, chưa sửa.

## Đã sửa gì

1. **fp16 hỏng vì một phép cộng**: `SpatialRegionGateV65` cộng chiều dài nét cả cửa sổ, vượt 65.504. Chỉ dưới fp16 thì cộng ở fp32 (`_sum_cells`). Model đường ống cũng dính.
   File nhớ kiểu số đổi phiên bản (`gpu.PLAN_REVISION`) để máy từng chọn fp32 tự đo lại.
2. **`models/lean.py`**: LayerNorm + Linear trên bảng cạnh dài thành một phép nhân (`norm_linear`; kernel LayerNorm của CUDA mất 37 ms cho 814k × 126);
   phép trên cạnh giữ bảng nút thay cho bản sao từng cạnh; MLP nhỏ tính lại; bảng cạnh rộng chạy theo khúc (`by_links`).
3. **Tự chọn theo máy**: đủ VRAM thì chỉ dùng phần làm nhanh (`resolve_lean`), thiếu mới tiết kiệm; `resolve_grad_ckpt` theo VRAM đo được; hết VRAM thì lùi từng mức.
   Worker dữ liệu theo số luồng CPU và giới hạn của container; batch infer theo VRAM; log báo khi GPU chờ dữ liệu quá 10 %.
4. **Hai lượt dựng khối đa giác chạy cùng lúc** ở tiến trình phụ (`engine/side_worker.py`), từ 400 nét được chọn và 3 luồng CPU trở lên. Lỗi thì làm tại chỗ.
5. **Dựng cache**: trang nặng trước, số tiến trình theo CPU và RAM trống.
6. **Worker không giữ bản sao riêng của bảng liên kết** (`data.pack_edges`): trước đây mỗi worker tự giữ một bản nén bảng liên kết của mọi trang nó đã gặp, tới khoảng 11 GB với 201 trang, 4 worker.
   Máy 31 GB bị hệ điều hành ngắt (mã -9) ngay sau epoch 1. Giờ nén một lần trước khi mở worker: trang chiếm 11,8 GB thay vì khoảng 16 GB, trống 13,3 GB suốt epoch 1.
   RAM trống vẫn giảm dần tới khoảng epoch 6 rồi đứng ở khoảng 8 GB (hai lượt 12 epoch, máy 31 GB).
7. **Hết VRAM** (`engine/oom.py`): trước đây lượt tính hỏng còn bị các biến `last_*` của model giữ lại, nên ba lần lùi liền nhau vẫn thiếu chỗ. Giới hạn T4 ở 10,7 GB:
   bản trước dừng hẳn; bản này hạ một mức cho đúng bước đó, hai lần trong 36 bước, vẫn 11,34 s mỗi bước (không hết VRAM: 11,28). Tới bước thứ ba mới giữ mức thấp.
   Trong lượt train 12 epoch, bản trước giữ mức thấp nhất từ epoch 9: 10,4 lên 12,9 s mỗi bước.
8. **Log mọi lựa chọn tự động và mọi lần phải hạ xuống**, kèm lý do chậm (`openstroke/log.py`; train ghi vào log của lượt chạy).

## Đã thử, không dùng

- Chỉ dựng lại phần quanh nét bổ sung: 95–100 % nét vẫn phải tính lại.
- `torch.compile` cho attention đồ thị và khối đầu mút: trainer thật 11,46 → 11,07 s, thêm 138 s khởi động. Có trong `compile=default`, mặc định tắt.
- Biên dịch khối belief, khối object: 2 phút mỗi khối; belief làm loss đổi.

## Đo ở máy khác

    python tools/do_toc_do.py --batch 4                  # G4, A100 80 GB; bản vẽ giả lập, không cần dữ liệu
    python tools/do_val.py --ckpt best.pt --data <dataset> --out moi.npz --amp bf16
    python tools/do_val.py --against fp32.npz cu.npz moi.npz

Chạy ở bản này, rồi chép `tools/do_*` sang bản cũ và chạy lại để so. So trong cùng một phiên: hai máy T4 của Kaggle có thể lệch nhau gấp rưỡi.

**Lặp lại bằng gói 0.69.10 cài từ GitHub** (cùng công thức, cùng seed, T4, 4,40 giờ, không lần nào hết VRAM): điểm tổng hợp 0,9497 (epoch 9), F2 0,951, POLY50 0,950, POLY75 0,945.
Thấp hơn lượt trên 0,003. Hai lượt chỉ khác phần xử lý hết VRAM và cách đọc RAM trống, lượt này không chạm tới phần hết VRAM, nên đây là dao động giữa hai lần train (phép tính GPU không tất định).
Chênh lệch cỡ 0,003 giữa hai lần train đơn lẻ vì vậy chưa nói lên điều gì.

---

# Tắt `cudnn.benchmark` khi train: bớt 30 % thời gian mỗi bước trên T4 — F386 (2026-12-26, `openstroke69-poly`)

Trainer thật, 119 bước mỗi bên, chạy lần lượt trên cùng một máy Kaggle T4, bản 0.69.10, công thức E193:

| Giây mỗi bước (4 cửa sổ) | Bật (mặc định cũ) | Tắt |
|---|---|---|
| Bước 1–118 | 10,31 | 6,91 |
| Bước 90–118 | 9,76 | 6,88 |

- Lượt train 12 epoch với benchmark bật vẫn 9,7–10,1 s mỗi bước ở epoch 10: chi phí dò không hết sau epoch đầu.
- Nguyên nhân: PyTorch dò thuật toán cho từng kích thước đầu vào mới. Conv1d của `path_enc` và của các tầng token có kích thước theo số nét, nên gần như mỗi cửa sổ là một kích thước mới.
- Không đổi phép tính, chỉ đổi thuật toán tích chập: loss ở bước 14 trùng nhau tới 3 chữ số. Cửa sổ lặp lại (đã dò xong) cũng không nhanh hơn khi bật: 2,21 / 2,32 s so với 2,08 / 2,14 s.
- Chưa đo trên G4, L40S, A100. Bật lại để so: `OPENSTROKE_CUDNN_BENCHMARK=1`.

**Còn lại sau khi tắt** (có bật công cụ đo): GPU ngồi không 2,7 trên 8,6 s mỗi bước vì khoảng 117.000 phép nhỏ, rải khắp model. Một lượt train với cửa sổ 1.000 nét, GPU gần như
không phải tính, mất 0,42 s (lô 1) và 0,65 s (lô 4) trên Xeon 2,0 GHz: đó là mức trên của phần do CPU. G4 mất khoảng 1,5 s mỗi bước.
Dữ liệu không phải chỗ nghẽn: 0,65 s CPU mỗi cửa sổ, 8 tiến trình cần khoảng 40 s cho một epoch.
