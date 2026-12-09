# OpenStroke60-Line: Cân bằng phân tầng affinity chéo kiểu nét, trần log-odds đa lớp thật & chặn khuếch đại lưới trục kết cấu

Sổ cái: F306–F307 (`OpenStroke58-Line` / `OpenStroke59-Line`), **F308** (giải phẫu sâu `E175 last.pt` trên lưới trục `doc000164`, mất cân bằng `94:1` cạnh chéo màu & rò trần `2×` `stage1_logit_cal_loss`). Giả thuyết: **H196** (`E176`).
Code:
- `openstroke/models/openstroke60_line.py`: `l1_affinity_loss_v60`, `stage1_logit_cal_loss_v60`, `LineBeliefRefinerV60`, `OpenStroke60Line`.
- `openstroke/data.py` (`inject_neg_dims_and_frames` bổ sung **Family C**: lưới trục kết cấu `220–880 pt` vuông góc 3–6 ngang × 5–12 dọc cùng bút ống), `openstroke/engine/trainer.py` (ưu tiên nạp trọng số EMA `ck["ema"]["module"]` khi warm-start từ `last.pt` + nối `l1_affinity_loss_v60` `w=0,25` & `stage1_logit_cal_loss_v60` `w=0,01`), `openstroke/models/__init__.py`, `openstroke/train.py`, `openstroke/ribbon.py`, `openstroke/gpu.py`.

Test: `tests/test_os60_line.py` (7 test, gồm khớp bước 0 `< 1e-5` trực tiếp trên checkpoint thật `E175/fold0/last.pt` EMA & `best.pt`). Model: `model=openstroke60-line` (bí danh `openstroke-line`). **+0 tham số mới** (`17.585.122`), warm-start trực tiếp từ `E175/fold0/last.pt` (`fitness 0,9339`, `main 0,907`, `branch 0,934`).

## 1. Bằng chứng (F307–F308: kết quả thật `E175` + giải phẫu 2 nút thắt cuối)

`E175` (`OpenStroke59-Line`, `15 ep / 1,61 h`, warm-start từ `E174`) đã **phá kỷ lục toàn dự án** ở `last.pt` (ep 15 EMA + TTA ×8): **`main = 0,907`** (`+0,018` vượt `E162 last 0,889`), **`branch = 0,934`**, **`macro = 0,921`**, **`fitness = 0,9339`** (`+0,0073` vượt đỉnh cũ `E162 0,9266`), **`Pipe R = 0,959`**, đồng thời sửa triệt để `doc000162` (`0,496 → 0,861`, `main 0,000 → 1,000`, `-88 %` FP vs `E162`) và dập loang refiner trên `doc000164` (`16/21` thanh về `p=0,0024`).

Tuy nhiên `Pipe F2 = 0,9532` chưa đạt `≥ 0,965` vì **đúng 3 cơ chế đo trực tiếp trên `E175` (`probe_e175.py` + `probe_e175_deep`):**

| Đo trực tiếp trên `E175` (`F307–F308`) | Số đo thật | Nguyên nhân gốc |
|---|---|---|
| **Mất cân bằng `19×` (`94:1`) cạnh chéo kiểu nét trong `l1_affinity_loss`** | Trên 4 trang Val lỗi: `same_l1` có `803 pos / 3.139 neg` (`20,4 %` dương, trọng số `2×`), còn **`cross_l1` (`~same_l1`) chỉ có `190 pos / 17.855 neg` (`1,1 %` dương — lệch `94:1`!)** → `Layer1AffinityNet` học đường tắt `same_l1 == 0 => a_ij ≈ 0,15–0,25` (`lan_fp_0875_p003` `a_ij->TP med = 0,248`, `lan_jrp_0913` `med = 0,147, max = 0,215` vs `same_l1 = 0,777–0,936`!) | `l1_affinity_loss` chỉ cân bằng dương/âm **toàn cục**, không phân tầng riêng cho `cross_l1` → tín hiệu giao T chéo màu `p_tee_max / cc_tee_seed` bị chia `5×` |
| **Lỗi hở `2×` trần mềm `stage1_logit_cal_loss` trên đầu ra 3 lớp** | `z0 = [+5, -5, -5]` có `|z0| ≤ 5` (phạt `0,0000`!) nhưng log-odds tiền cảnh thật **`b0 = logsumexp(-5,-5) - 5 = -9,31`** (và `+10,31` cho FP!) → đo thật `b_s1` vọt tới `[-8,69, +9,65]` trên `doc000164`, `-6,91` trên `lan_fp_0875_p003`, `-7,05` trên `lan_jrp_0913` | `openstroke58.py:123` kẹp từng `|z0_c| ≤ 5` thay vì kẹp log-odds thật `|b0| ≤ 5` & khoảng vai trò `|u_max - u_min| ≤ 5`, cộng trọng số `0,002` quá nhẹ |
| **Ma trận lưới trục kết cấu `5 × 14` (`doc000164`, `9.721 pt` FP)** | `5` trục ngang `L = 832,9 pt` × `14` trục dọc `L = 276,8 pt` cắt vuông góc trong đúng bút đen của ống; `E162` chỉ nhầm `2/14` thanh đi qua vùng ống (`0,928 / 0,702`, `18/22` thanh khác chỉ `0,015–0,085`), còn `tpl_step` (`tpl_loo_hi` norm **`2,414`** — lớn nhất refiner!) khuếch đại 2 thanh mồi thành cả 14 thanh dọc + 5 thanh ngang! | `neg_dims` Family B chỉ vẽ bảng nhỏ `55–240 pt`, chưa có **lưới trục kết cấu lớn `220–880 pt`** cắt qua mặt bằng; và refiner chưa từng luyện **gai mồi cục bộ (`15–40 %` thành viên mẫu lặp nền dương, `60–85 %` còn lại âm)** |

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

| Bài học (F307–F308) | Cơ chế `v60-line` (**`+0` tham số mới**, khớp bước 0 `< 1e-5` từ `E175`) | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| `cross_l1` lệch `94:1` làm `l1_aff` dìm cạnh giao T chéo màu xuống `0,147–0,248` (`0875p3`, `jrp0913`) | **`l1_affinity_loss_v60`** (`w = 0,25`): cân bằng 50/50 dương/âm **độc lập bên trong `same_l1` (`0,55`) và bên trong `cross_l1` (`0,45`)** (zero CPU sync) + tăng Mode C che trọn kiểu nét/lớp lên **`35 %`** cửa sổ `trig` trong `LineBeliefRefinerV60` | `a_ij` giao T chéo màu bật từ `0,15–0,25` lên **`≥ 0,70`**, kéo `lan_fp_0875_p003 R` (`0,755 → ≥ 0,88`, `main 0,000 → ≥ 0,65`) & `lan_jrp_0913 R` (`0,846 → ≥ 0,89`) | `a_ij->TP` chéo màu vẫn `< 0,40`, HOẶC `lan_fp_0875_p003` không tăng R/main, HOẶC `P` tụt `< 0,94` |
| `stage1_logit_cal_loss` rò `2×` (`b0 = ±10,3` phạt `0`) đẩy `b_s1` ra ngoài vùng cứu/dập của refiner | **`stage1_logit_cal_loss_v60`** (`w = 0,01`, `margin = 5,0`): kẹp trực tiếp log-odds thật `|b0| ≤ 5,0` + khoảng vai trò `|z_fg_max − z_fg_min| ≤ 5,0` + trung bình `|mean(z0)| ≤ 2,0` | Giữ `|b_s1|` gọn trong `[-5,5, +5,5]`, để refiner vừa cứu được ống sót vừa dập được FP | `|b_s1|` vẫn vọt `> 8` hoặc `F2` Stage-1 tụt |
| `doc000164` có lưới trục kết cấu `5×14` (`276–833 pt`) bị `tpl_step` khuếch đại từ `2/14` lên `14/14` | **`neg_dims` Family C** (`65 %` lượt): tổng hợp lưới trục kết cấu vuông góc `220–880 pt` (3–6 ngang × 5–12 dọc, giãn cách nhịp không đều + thò đầu trục CAD, cùng bút ống, `label=0`, giao cắt `kind=4|16`) + **`LineBeliefRefinerV60` gai mồi cục bộ (`25 %` `trig`)** nâng đúng `15–40 %` thành viên mẫu lặp nền lên `[+2,0, +5,5]` trong khi giữ `60–85 %` còn lại âm | **`doc000164 P` nhảy từ `0,349` lên `≥ 0,80`** (`F2 ≥ 0,92`), không làm rơi nhánh song song thật | `doc000164 P < 0,65` hoặc các trang khác giảm `> 0,005` |
| `E175 last.pt` (EMA ep 15, `fitness 0,9339`) mạnh hơn `best.pt` (`0,9260`), nhưng `Trainer.build_model` nạp `ck["model"]` thô khi truyền `weights=.../last.pt` | **`Trainer.build_model` ưu tiên nạp `ck["ema"]["module"]`** khi warm-start từ `last.pt` → khởi chạy `E176` trực tiếp từ đỉnh EMA `0,9339` với `20` epoch đầy đủ | Hội tụ mượt ngay từ ep 1, không giật lùi đầu run | Ep 1–2 tụt sâu `> 0,02` so với `E175 last` |

## 3. Chi tiết

- **Khối mượn / license:** giữ nguyên nền `OpenStroke59-Line` (`ResNet18-FPN` BSD-3-Clause, `PTv3` MIT, `PyTorch` BSD-3-Clause; 0 PyMuPDF). 0 layer PDF (`no_layers=True`), đầu vào không mất thông tin (`ribbon_canon=False`, `ribbon_aug=0,25`).
- **Tham số (đo trực tiếp từ `build(..., img_pretrained=False)`):**
  - `OpenStroke59-Line` (3 lớp FIRE): `17.585.122`
  - **`OpenStroke60-Line` (3 lớp FIRE)**: **`17.585.122`** (**`+0` tham số mới**, bản nhị phân 1 lớp `17.581.394`).
- **Khởi tạo bước 0 & bất biến:** kiểm chứng trực tiếp trên cả checkpoint thật `E175/fold0/last.pt` (EMA) lẫn `best.pt` (**`100 %` trọng số khớp 1:1, `max|diff| < 1e-5`**), bất biến tiền cảnh `< 1e-6`, 0 layer PDF (`tests/test_os60_line.py`).
- **Chi phí:** thời gian forward/train y hệt `OpenStroke59-Line` (~`5,5–6,0 phút/epoch`, ~`2,0 h` / `20` epoch trên RTX PRO 6000).

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

Khởi tạo từ EMA của `E175/fold0/last.pt` (`openstroke59-line`, `fitness = 0,9339`), `20` epoch (`lr0 = 0,0005`), tập `fire_3cls_v5` đóng băng, preset `openstroke60-line`. Đánh giá đầy đủ raw (Val13 TTA ×8) và hậu kỳ (`openstroke scores --split all` + `eval_fire_postproc_all.py`) trên **toàn bộ Train (`109` dương) + Val13 + Tập âm (`31` trang)**.

| Thước đo (FIRE 3 lớp, 0 layer) | Mốc `E162` (`v49`) | `E175 last` (`v59-line`) | **Kỳ vọng `E176` (`OpenStroke60-Line`)** |
|---|---:|---:|---:|
| Val13 raw **`pipe(1+2) F2`** (`P` / `R`, TTA ×8) | `0,957` (`0,958 / 0,957`) | `0,953` (`0,931 / 0,959`) | **`≥ 0,965`** (`P ≥ 0,955`, `R ≥ 0,968`) |
| Val13 raw **`main` / `branch` / `macro_fg`** | `0,889 / 0,927 / 0,908` | `0,907 / 0,934 / 0,921` | **`≥ 0,920 / ≥ 0,940 / ≥ 0,930`** |
| Val13 raw `fitness` | `0,9266` | `0,9339` | **`≥ 0,945`** |
| Val13 raw `doc000164` (`P` / `F2`) | `0,668 / 0,909` | `0,349 / 0,728` *(best)* | **`P ≥ 0,80` / `F2 ≥ 0,92`** |
| Val13 raw `lan_fp_0875_p003` (`R` / `F2`) | `0,837 / 0,859` | `0,755 / 0,786` *(best)* | **`R ≥ 0,88` / `F2 ≥ 0,89`** |
| Val13 raw `lan_jrp_0913_p001` (`R` / `F2`) | `0,846 / 0,863` | `0,846 / 0,861` *(best)* | **`R ≥ 0,89` / `F2 ≥ 0,89`** |
| Sau hậu kỳ — **Val13 `Line F2`** (`worst page`) | `0,9518` (`0,8286`) | `0,9415` (`0,7184`) *(best)* | **`≥ 0,962`** (**`worst ≥ 0,880`**) |
| Sau hậu kỳ — **Train (`109p`) + Tập âm (`31p`)** | Train `36p 0,980` / `31/31` sạch | *(chưa chạy full)* | **Train `≥ 0,980`**, **`31/31` âm sạch (`≤ 100 pt`)** |

- **Đạt H196:** Val13 raw `Pipe F2 ≥ 0,962` (`P ≥ 0,950`, `R ≥ 0,965`) **VÀ** `fitness ≥ 0,940` **VÀ** `doc000164 P ≥ 0,75` **VÀ** hậu kỳ Val13 `Line F2 ≥ 0,960` (`worst page ≥ 0,870`) **VÀ** `31/31` trang âm sạch.
- **Bác bỏ:** Val13 raw `Pipe F2 ≤ 0,955`, HOẶC `fitness ≤ 0,934` (không vượt `E175 last`), HOẶC `doc000164 P < 0,65`, HOẶC trang âm nổ FP `> 500 pt`.

## 5. Lệnh

Cài bản mới nhất từ `main` trên Colab:

```bash
!pip install -U --force-reinstall --no-deps git+https://github.com/Nguyenchitrai62/OpenStroke.git@main
```

Train `OpenStroke60-Line` (`E176`, warm-start từ EMA của `E175/fold0/last.pt`, `20` epoch):

```bash
!openstroke train \
  data=/content/fire3_v5/fire_3cls_v5 \
  model=openstroke60-line \
  weights=/content/drive/MyDrive/Train/OpenStroke59_FIRE/e175_os59_line_fire3_v5/fold0/last.pt \
  epochs=20 \
  project=/content/drive/MyDrive/Train/OpenStroke60_FIRE \
  name=e176_os60_line_fire3_v5
```

Ngay sau khi train xong, chạy thêm 1 cell (~2 phút GPU) để xuất điểm cho đủ **153 trang (109 Train dương + 31 Train âm + 13 Val)** phục vụ chấm hậu kỳ toàn cục:

```bash
!openstroke scores \
  model=/content/drive/MyDrive/Train/OpenStroke60_FIRE/e176_os60_line_fire3_v5/fold0/best.pt \
  data=/content/fire3_v5/fire_3cls_v5 \
  split=all tta=1
```

## 6. Kết quả thật

Đã hoàn tất đầy đủ **`15/15` epoch GPU + TTA ×8 (`finish_fold`) + chấm hậu kỳ toàn cục đủ `153/153` trang** (`E176`, `e176_os60_line_fire3_v67`, warm-start từ EMA của `E175/fold0/last.pt`, `datasets/fire_3cls_v6`, lưu tại `F:\Downloads\e176_os60_line_fire3_v67`; xem F311 & F313). *(Lưu ý công bằng: chênh lệch đổi nhãn `v5 → v6` trên Val13 chỉ `+0,0007` đồng đều trên mọi model; mọi đối chứng dưới đây đều chấm trên **cùng `fire_3cls_v6`**.)*

### 6.1. So sánh công bằng trên `fire_3cls_v6` (Raw Val13 TTA ×8 + Hậu kỳ toàn cục `109` Train dương + `13` Val + `31` trang âm)

| Thước đo (FIRE 3 lớp, 0 layer, cùng `fire_3cls_v6`) | `E162 last` (`v49`) | `E175 best` (`v59-line`) | `E176 best` (ep 11) | **`E176 last` (ep 15 EMA, khuyến nghị)** |
|---|---:|---:|---:|---:|
| Val13 raw **`pipe(1+2) F2`** (`P` / `R`, TTA ×8) | `0,9556` (`0,976 / 0,950` `@0,30`) *(best `0,9576`)* | `0,9506` (`0,922 / 0,958` `@0,15`) *(last `v5: 0,9532`)* | `0,9553` (`0,943 / 0,958` `@0,20`) | **`0,9576`** (`0,950 / 0,959` `@0,20`; **`@0,50: 0,9544`** `P 0,971 / R 0,950`) |
| Val13 raw **`main` / `branch` / `macro_fg`** | `0,890 / 0,927 / 0,908` | `0,890 / 0,931 / 0,910` *(last `0,907 / 0,934 / 0,921`)* | `0,903 / 0,936 / 0,919` | **`0,914 / 0,935 / 0,924`** *(kỷ lục mới toàn dự án!)* |
| Val13 raw **`fitness`** (`0,4·Pipe + 0,6·macro`) | `0,9273` *(best `0,9260`)* | `0,9265` *(last `v5: 0,9339`)* | `0,9337` | **`0,9375`** *(v5: `0,9367` — **kỷ lục toàn dự án**, `+0,0102` > `E162`!)* |
| Val13 raw **`doc000164`** (`P` / `F2`) | `0,720 / 0,924` | `0,349 / 0,728` *(`@0,50: 0,429 / 0,788`)* | `0,505 / 0,835` | **`@0,20: 0,583 / 0,874`** · **`@0,50: 0,762 / 0,940`** *(vượt `E162`, `+15,2 %` vs `E175 @0,50`!)* |
| Val13 raw **`doc000162`** (`R` / `F2`) | `0,917 / 0,865` | `0,854 / 0,864` *(`@0,50: R 0,210 / 0,250`)* | `0,936 / 0,883` | **`@0,20: 0,920 / 0,879` (`main = 1,000`!)** · `@0,50: R 0,774 / 0,777` |
| Val13 raw **`lan_fp_0875_p003`** (`R` / `F2` / `main`) | `0,811 / 0,839` (`0,551`) | `0,753 / 0,784` (`0,000`) | `0,767 / 0,793` | **`0,791 / 0,814` (`main 0,236`, `branch 0,908`)** |
| Val13 raw **`lan_jrp_0913_p001`** (`R` / `F2`) | `0,842 / 0,867` | `0,846 / 0,861` | `0,845 / 0,864` | `0,845 / 0,863` *(`@0,50: P 0,971, F2 0,867`)* |
| **Sau hậu kỳ — Val13 `Line F2`** (`main` / `branch` / `Fit typed` / `worst`) | `0,9532` (`0,931 / 0,937 / 0,855 / 0,853`) | `0,9424` (`0,903 / 0,928 / 0,850 / 0,718`) | `0,9490` (`0,915 / 0,934 / 0,858 / 0,800`) | **`@0,50: 0,9529`** (`P 0,964 / R 0,950`, `main 0,923 / branch 0,934`, `Fit typed 0,860`, `worst 0,792`) · `@0,20: 0,9508` (`Fit typed 0,861`, `worst 0,796`) |
| **Sau hậu kỳ — `Train-109` dương** (`Line F2` / `Fit typed` / `worst`) | *(chỉ có 36p cũ `0,980`)* | *(chưa chạy full)* | *(chưa chạy)* | **`@0,50: 0,9812`** (`P 0,944 / R 0,991`, `main 0,918 / branch 0,940`, `Fit typed 0,908`, **`worst 0,863`**) |
| **Sau hậu kỳ — `ALL-122` dương (`109` Train + `13` Val)** | — | — | — | **`@0,50: Line F2 = 0,9791`** (`P 0,945 / R 0,988`, `macro 0,929`, `Fit pos 0,931 / typed 0,904`) |
| **Sau hậu kỳ — Tập âm `Neg-31` (`31` trang)** | `31/31` sạch | *(chưa chạy)* | *(chưa chạy)* | **`@0,50: 30/31` trang `0 pt`, tổng FP chỉ `13 pt` (`0,4 pt/trang`!)** · `@0,20/@0,30: 30/31` (`52 pt`) |

### 6.2. Kết luận H196 & nút thắt còn lại

- **Kết luận thẳng thắn theo tiêu chí ghi trước:** **`E176 last` (`last_deploy.pt @0,50` hoặc `@0,20–0,30`) vượt `E175` toàn diện trên mọi thước đo và lập kỷ lục mới toàn dự án FIRE** về raw `Pipe F2` (`0,9576`), `F2@0.5` (`0,9544`), `main` (`0,914`), `branch` (`0,935`), `macro` (`0,924`), `fitness` (`0,9375`, `+0,0102` > `E162`), giải quyết mạnh lưới trục `doc000164` (`@0,50: P 0,762 / F2 0,940`, `+15,2 %` vs `E175`), vượt kỳ vọng `Train-109` (`0,9812 ≥ 0,980`) và giữ `Neg-31` cực sạch (`13 pt @0,50 ≤ 100 pt`). Tuy nhiên **chưa đạt đủ các ngưỡng gắt của H196** (`Pipe F2 0,9576 < 0,962`, `fitness 0,9375 < 0,940`, hậu kỳ Val13 `Line F2 0,9529 < 0,960`, `worst page 0,798 < 0,870`).
- **2 trang nút thắt cuối cùng của FIRE Val13:** `9/13` trang đã đạt `0,946–0,999` (và `doc000164` đạt `0,940 @0,50`); phần hở cuối tập trung ở đúng 2 cụm chéo màu: **`lan_fp_0875_p003`** (`main` hồng mới hồi `0,000 → 0,236`) và **`lan_jrp_0913_p001`** (`249` nét đứt chéo màu `0,863–0,867`). Trong thực chiến, **`E176 last_deploy.pt` (ep 15 EMA)** là bản FIRE 3 lớp tổng quát tốt nhất hiện tại (cân bằng giữa raw `main/branch`, độ chuẩn xác `@0,50`, `doc000162`/`doc000164` và `31` trang âm siêu sạch `13 pt`).

## 7. Phụ lục: kiến trúc theo lớp

Kích thước ghi cho cấu hình FIRE 3 lớp chuẩn (`dims=(64,96,128,192,256)`, `stroke_classes=3`, `N ≤ 65.536`). Toàn bộ `17.585.122` tham số của `OpenStroke59-Line` được giữ nguyên 1:1 (**`+0` tham số mới**).

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD-3-Clause). Xanh lá: tự viết (kế thừa `OpenStroke59-Line`). Cam: mới / nâng cấp ở `v60-line`. Nét đứt: tín hiệu cấu trúc / mất mát phân tầng khi train.

```mermaid
flowchart TB
  IN[/"Nét vector 0 PDF layer + aug neg_dims (thêm Family C lưới trục kết cấu 220–880pt, mới)<br/>N × (47D + 16 điểm) + đồ thị g3 / g5c1 (dash kind&2 ≤ 24pt + contact 2,5pt)"/]
  EMB["ShapeEncoder + PathConv1D + 18D topo_mlp"]

  subgraph IMG["Nhánh ảnh ImageBranchV58Line · 11,53M"]
    direction TB
    RN["ResNet18 (ImageNet)<br/>/4 /8 /16 /32 · 11,17M"]
    CAD["CADStemV2 + FPN (/4) + cad_hi (/2) + proj_true_ep + proj_hi_tep"]
    RN --> CAD
  end

  UNET["PTv3 U-Net 5 tầng (64→256→64) · 5,61M"]
  TPL["CongruentTemplateContext (21,6K) + tpl_dash_proj (192)"]
  GAT["GraphAttentionV51 ×4 + StyleGlobalV49 (page_gate_drop_p=0,25 + page_gate_loss_v59)<br/>+ LearnedCompBridgeV49 + Diffusion + Layer1EndpointBlock"]
  Z0["Stage-1 head → z0 (B, N, C)<br/>+ stage1_logit_cal_loss_v60 (mới · w=0,01: kẹp thật |b0|≤5 & |u_spread|≤5)"]
  AFF["Layer1AffinityNet (11,5K)<br/>+ l1_affinity_loss_v60 (mới · w=0,25: cân bằng 50/50 độc lập same_l1 & cross_l1)"]

  subgraph REF60L["LineBeliefRefinerV60 (mới · 13,3K, +0 tham số, K=6 bước)"]
    direction TB
    MASK["50/50 cửa sổ + Mode C che trọn kiểu nét/lớp (35%)<br/>+ gai mồi cục bộ 15–40% mẫu lặp nền (25% trig) chặn khuếch đại lưới trục"]
    CH1["Kênh 1 b_pipe (6 bước): step_mlp + tpl_step + v59_step Linear(7→64)<br/>(p_cross_max, p_tee_max, tee/cross_cnt, dash_chain_frac, cc_tee_seed, cc_tee_sum)"]
    CH2["Kênh 2 u_role (6 bước): gom q_t theo a_ij·p_pipe_j + đảo vai trò cụm kiểu nét"]
    REC["Tái dựng bất biến tiền cảnh: z_fg = z_bg + b_pipe + log_softmax(u_role)<br/>⇒ P(pipe) ≡ sigmoid(b_pipe) bất biến < 1e-6"]
    MASK --> CH1 & CH2
    CH1 -. "p_pipe_j" .-> CH2
    CH1 & CH2 --> REC
  end

  OUT[/"z_final (B, N, C) → hierarchical_line_loss_v59<br/>0,65·L_pipe(pw=3,0, ls=0,015) + 0,35·L_role có trọng số chiều dài (L+1)^0,25"/]

  IN --> EMB & RN & CAD & AFF
  EMB & CAD --> UNET --> TPL --> GAT --> Z0 --> MASK
  AFF -. "a_ij (đã giải phóng cross_l1!)" .-> CH1 & CH2
  REC --> OUT

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class EMB,CAD,UNET,TPL,GAT,CH1,CH2,REC,OUT own
  class Z0,AFF,MASK newv
  class IN io
```

### Phần mới trên nền `OpenStroke59-Line` (`E175`): `+0` tham số (nâng cấp loss, huấn luyện refiner & dữ liệu)

| Khối | Lớp / Cơ chế | Ra | Tham số |
|---|---|---|---:|
| **`l1_affinity_loss_v60`** *(mới)* | Cân bằng 50/50 dương/âm phân tầng độc lập trong `same_l1` (`0,55`) & `cross_l1` (`0,45`), `w = 0,25` | scalar | `0` |
| **`stage1_logit_cal_loss_v60`** *(mới)* | Kẹp mềm log-odds thật `|b0| ≤ 5,0` + khoảng vai trò `|u_spread| ≤ 5,0` + `|mean(z0)| ≤ 2,0`, `w = 0,01` | scalar | `0` |
| **`LineBeliefRefinerV60`** *(mới)* | Gai mồi cục bộ `15–40 %` thành viên mẫu lặp pure-BG (`25 %` `trig`) + nâng Mode C che trọn kiểu nét/lớp lên `35 %` | `(B, N, C)` | `0` |
| **`inject_neg_dims_and_frames` Family C** + **EMA warm-start** *(mới)* | Lưới trục kết cấu `220–880 pt` (3–6 ngang × 5–12 dọc, cùng bút ống, `label=0`) + ưu tiên nạp `ck["ema"]["module"]` từ `last.pt` | batch / ckpt | `0` |

### Tổng hợp

| Phần | Tham số | Tỉ lệ | Nguồn |
|---|---:|---:|---|
| Nhánh ảnh ResNet18 (`stem + layer2–4`) | `11,17M` (`11.166.912`) | `63,50 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa từ `OpenStroke59-Line` (`E175`) | `6,42M` (`6.418.210`) | `36,50 %` | tự viết (`openstroke49`..`59-line`) |
| **Phần mới `OpenStroke60-Line`** (loss phân tầng, trần log-odds, refiner & aug) | **`0`** | **`0,00 %`** | tự viết |
| **Tổng (`openstroke60-line`, 3 lớp FIRE)** | **`17,59M` (`17.585.122`)** | | `36,50 %` tự viết |
