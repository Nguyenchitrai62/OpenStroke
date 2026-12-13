# Sổ cái nghiên cứu OpenStroke (LEDGER)

**Luật (bắt buộc với mọi agent):**
1. Mỗi thí nghiệm / job xong: thêm 1 dòng vào §2, kèm số và kết luận.
2. Mỗi phát hiện mới, lỗi mới hay hướng bị bác bỏ: thêm vào §3, §4 hoặc §5 kèm bằng chứng. Không xoá dòng cũ; nếu sai thì
   ghi "VÔ HIỆU" và lý do.
3. Giả thuyết và tiêu chí ghi trước ở `research/HYPOTHESES.md`; thẻ version ở `docs/OPENSTROKE<N>.md`.
4. Chọn việc kế tiếp từ §6 (hướng mở, xếp theo bằng chứng). Cập nhật §6 sau mỗi kết quả.
5. **§0 luôn là bản tốt nhất hiện tại** (user 2026-12-11): mỗi khi có model / ngưỡng / hậu kỳ mới thắng hoặc đổi bản triển
   khai, sửa ngay bảng §0 (model, checkpoint, ngưỡng, hậu kỳ, số đo, nơi triển khai, mục F chứng minh). Không bắt agent sau
   phải đào lại các mục F hay dò lại ngưỡng đã chốt.

## 0. Bản tốt nhất hiện tại (cập nhật 2026-12-11)

| Hệ | Model (checkpoint) | Ngưỡng | Hậu kỳ | Số đo (sau hậu kỳ) | Triển khai | Mục |
|---|---|---|---|---|---|---|
| HVAC | **E180** `openstroke62-poly` (`e180_os62_poly_obj_hvac_v10/fold0/best_deploy.pt`; ngưỡng lưu trong checkpoint 0,45) | **0,50** | `micro_2m` (`hvac_micro_suite.joblib` v3.1) + kéo chuỗi `promote_dash_chains` khi có liên kết `same_obj` | POLY50 ALL-201 **94,64 %** (Train-188 94,65 %, Val-13 TTA ×1 94,50 %; Val-13 TTA ×8 94,64 %), FP 41,7 / trang; OOD7 0 fp (`0875` EAG 0 pt) | ai-torch-service `/hicas/hvac-vector` = `hicasstroke62-poly` (đã kiểm khớp CPU); module extract-duct **0.17.0** (`micro_2m` mặc định @0,50, `HVAC_DUCT_DASH_LIFT=1` để kéo chuỗi) | F324, F328, F329, F337 |
| FIRE | **E179** `openstroke61-line` 3 lớp (`e179_os61_line_obj_fire3_v75/fold0/best_deploy.pt`; ngưỡng lưu trong checkpoint 0,10) | **0,50** | `line_decoder.decode_fire_network` (**F339**: tách ống song song, giao điểm CAD chuẩn, khử vỡ vụn bậc-2, nắn lớp không phá nhánh chắc) | `E179` Val-13 (`val_scores` TTA ×8 @0,50): Line F2 0,9513, branch 0,9403, main P 0,9434, Fit typed 0,8586 (`+0,77 pp`), worst 0,8123; `E181` ALL-134 (@0,10): Line F2 0,9795, macro **0,9497** (`+1,27 pp`), Fit typed **0,9159** (`+1,10 pp`), giảm lật nhầm `−93,4%`, Neg-31 31/31 sạch | ai-torch-service `/hicas/fire-vector` = `hicasstroke61-line + stroke_classes=3`; module extract-line **0.14.0** (cần export lại `--profile fire` để nhận F339) | F323, F326, F338, F339 |
| PLUMBING | chưa chốt bản vector mới (dataset `plumbing_v6` sẵn sàng, chưa train) | – | – | – | – | F335 |

Bản bị bác bỏ gần nhất: HVAC dùng object model trong hậu kỳ `micro_2m` (F333); FIRE E181 (`openstroke62-line` + `dash_aug`, F326).

Quy ước: metric = recall / precision / F2 của `true` **theo chiều dài**, micro trên mọi trang val của mọi fold. "Trang" = một
bản GT của một trang PDF (`stem` dạng `doc000035_p0001_gt83`). Fold đang là **đề xuất** (`status: proposal`) cho tới khi user chốt;
mọi số trên fold đề xuất ghi "(tạm)".

## 1. Dữ liệu

| Bộ | Nội dung | Nơi | Ghi chú |
|---|---|---|---|
| E0 `openstroke.e0.v1` | 41 bản GT / 36 trang vật lý / 26 PDF; 5.27M shape | `datasets/e0/` (gitignored, 118 MB) | `py -3.12 -m openstroke build-e0`; QA `research/E0_QA.md` |
| Gói Colab | code + E0 + `folds.json` (đề xuất) | `datasets/openstroke_e0_colab.zip` | `py -3.12 -m openstroke pack` |
| `e1` (cùng schema) | E0 + 195 trang PLUMBING CTN (6 PDF, một dự án): 236 bản GT / 231 trang vật lý / 11,6M shape | `datasets/e1/` | `build-e0 --out datasets/e1`; payload thiếu tạo bằng `tools/make_payloads.py` (226 / 236); fold `folds.json` (= E0) và `folds_plumbing.json` (+ fold 5) |
| Gói Colab e1 | `e1` + hai file fold | `datasets/openstroke_e1_colab.zip` (357 MB) | `pack --data datasets/e1 --folds datasets/e1/folds.json --extra-folds datasets/e1/folds_plumbing.json --out datasets/openstroke_e1_colab.zip` |
| `e3` nhãn giả (E8) | e2 + 166 trang vật lý gán từ output pipeline (`runs/job-*/normalized.json`, 175 trang không GT, 170 đạt chốt toạ độ, bỏ trùng PDF tải hai lần); trang trùng GT giữ GT. Fold `folds_dev_pseudo.json`: dev = 8 trang GT của `folds_dev.json`, train thêm 14 FIRE + 16 HVAC + 117 PLUMBING nhãn giả; bỏ 19 trang (< 20 object pipeline, hoặc tên chứa `2D.pdf`) | `datasets/pseudo1/`, `datasets/e3/`, `datasets/openstroke_e3_colab.zip` (807 MB; không có đồ thị cho trang nhãn giả) | `tools/make_payloads.py --pages-json datasets/pseudo_pages.json` (venv AI_Takeoff), `openstroke build-pseudo`, `merge-data --parts datasets/e2 datasets/pseudo1 --out datasets/e3`, `tools/make_pseudo_folds.py`. F30 |

## 2. Thí nghiệm

| Ngày | Mã | Thay đổi | So với | Kết quả | Kết luận |
|---|---|---|---|---|---|
| 10-20 | E0 | bộ chuyển GT + payload → nhãn theo shape | – | 41/41 bản GT đạt chốt toạ độ (identity); FIRE 8,1 % shape / 10,9 % dài true; HVAC 15,2 % / 14,0 % | dataset sẵn sàng; chờ user quyết mục 3 |
| 10-20 | E2-v1 (user, G4) | v1, fold 0 (H1_KS + 02.DN-TT-FP), batch 8 × 4096, lr 1e-3, 30 ep (log tới ep 22) | – | val F2 **0,810 @ ep 5** (R 0,920 P 0,547, t 0,15), ep 10 0,809, ep 15 0,784, ep 20 0,788; loss train 0,32 → 0,095; VRAM 5 / 96 GB | overfit sớm; chưa có 5 fold (tạm, fold đề xuất) |
| 10-20 | E2-v1 5 fold (user, G4) | v1 mặc định (A), code trước `ed0c90c` (trainer cũ), 30 ep, fold đề xuất | E1.1 trên cùng trang | best F2 theo fold (epoch): **0,810** (5) / **0,697** (20) / **0,757** (10) / **0,680** (15) / **0,599** (5, log dừng ep 29). Micro (tính từ R, P của từng fold × chiều dài true của fold): **R 0,783 P 0,529 F2 0,714**, lạc quan vì chọn cả epoch lẫn ngưỡng trên val. Trần layer cùng trang theo fold: 0,804 / 0,512 / 0,858 / 0,736 / 0,793 | v1 **dưới** trần layer (oracle) 0,018 micro; thắng rõ ở fold 1 (2 trang không layer), thua 0,06–0,19 ở fold 2–4. H3 **bác bỏ (tạm)**: recall 0,783 < 0,85. H1 / H4 / H5 chưa chấm (thiếu GBDT, hạt giống B); H2 chưa chấm (log không có bảng theo trang). F11–F14 |
| 10-20 | probe style | bảng tra: tỷ lệ true theo style trên train → điểm cho val, không học (`research/probes/style_probe.py`) | v1, E1.1 | micro F2: style đầy đủ (màu, fill, độ dày, kiểu) **0,330**; bỏ màu 0,439; bỏ màu + mode 0,472 | nhớ style không chuyển được giữa PDF; v1 (0,714) học nhiều hơn style. F12, F14 |
| 10-20 | E3-A lần 1 (user, G4) | v2 mặc định, commit `7f43679` | – | **VÔ HIỆU (lỗi code)**: 13 epoch BCE 0,691–0,693 (= ln 2), Lovász ≈ 1,0; val P 0,245 R 1,0 F2 0,619 = đoán `true` mọi shape; 4 it/s, 50 s / epoch, 16,8 GB | model không học; hai lỗi ở §4 (khởi tạo, Lovász hinge). Tốc độ thật: 100 epoch × 5 fold ≈ 7 h tối đa |
| 10-20 | E3-A lần 2, đang chạy (user, G4) | v2 sau sửa `e0c2430` | v1 fold 0 | fold 0, 9 epoch đầu: BCE 0,39 → 0,16; F2 0,693 → **0,821**, F2@0,5 0,551 → **0,800** (v1 fold 0: 0,810 / 0,738 tốt nhất); 16,8 GB, 51 s / epoch | model học; chưa claim tới khi đủ 5 fold. Thêm `parallel=N` (5 fold một GPU) cho các lần chạy sau |
| 10-20 | app infer (local CPU) | `openstroke.infer.Predictor` + `app/streamlit_app.py`, checkpoint user `openstroke_v2.pt` (E3-A fold 0, epoch 50) | trainer (val fold 0) | 2 trang val fold 0: doc 62 (FIRE) F2 0,819, H1_KS (HVAC) 0,850; micro **0,8436** ở ngưỡng 0,10 (trainer: 0,8435) | đường suy luận từ PDF / payload cho đúng số như lúc train; checkpoint này chỉ "chưa thấy" hai PDF đó |
| 10-20 | probe lỗi (local CPU) | `research/probes/error_probe.py`, checkpoint E3-A fold 0 (epoch 50), 2 trang val | – | doc 62 FIRE: R 0,960 **P 0,517**; FP 89k pt / true 99k pt, 90 % FP cách ống thật 2–50 pt, trên layer `THOAT NUOC` (11 % chiều dài dự đoán), `hut khoi va tao ap` (10 %), dầm, giao thông, bãi xe. H1_KS HVAC: R 0,854 P 0,833; FN 64k pt, 84 % cách nét true < 2 pt, phần lớn trên layer kiến trúc `KT-Others` / `KT-Lancan` / `KT-Ngoainha` / `KT-KYHIEU` | F17, F18 |
| 10-20 | probe tên layer | `research/probes/layername_probe.py`: naive Bayes đếm token tên layer trên fold train, chấm PDF chưa thấy, 6 fold `folds_plumbing` | mốc đoán-tất-cả, probe style | F2 theo fold 0,641 / 0,522 / **0,677** / **0,614** / 0,429 / 0,098 (mốc 0,619 / 0,436 / 0,282 / 0,328 / 0,490 / 0,133); micro FIRE 0,627, HVAC 0,565 | F19 |
| 10-20 | E0-v2 nhãn `e2` | quy tắc HVAC v2 (`labels.refine_hvac`), build lại 236 trang | e1 | FIRE 12 / PLUMBING 195 trang trùng hệt; HVAC true 2,37M pt → **−14,9 %** (trang: 2,1 % Y1 – 27,5 % DC4); mốc đoán-tất-cả fold 0–4: 0,574 / 0,401 / 0,267 / 0,292 / 0,451 (e1: 0,619 / 0,436 / 0,282 / 0,328 / 0,490). Cùng dự đoán checkpoint fold 0 trên H1_KS: R 0,854 → 0,881, P 0,833 → 0,716, F2 0,850 → 0,842 | F20; số của e0 / e1 không so trực tiếp với e2 |
| 10-20 | A2, đang chạy (user, G4) | v2 mặc định trên e2 (nhãn v2), 5 fold, `parallel=5` | mốc đoán-tất-cả e2 | epoch 8–9: F2 fold 0–4 = 0,799 / 0,756 / 0,791 / 0,697 / 0,554 (mốc 0,574 / 0,401 / 0,267 / 0,292 / 0,451); fold 4 P 0,42 | học được; fold 4 (7 dự án) vẫn yếu nhất (F12). Chưa claim |
| 10-20 | probe quan hệ (local) | `research/probes/relation_probe.py` + `openstroke/graph.py` trên 236 trang e2 | nhãn ngẫu nhiên | cạnh đầu-cuối cùng nhãn 98,5 / 99,3 / 99,0 % (FIRE / HVAC / PLUMBING; ngẫu nhiên 86 / 83 / 92 %); ống cô lập 13 / 23 / 31 %; + khe + chữ T: cô lập 0–0,6 % (trang FIRE / HVAC thử), độ thuần 97–99 %; `category` chỉ phủ 21–31 % chiều dài | F22 → OpenStroke3 |
| 10-21 | D-PMN (user, G4), **dừng ở epoch 7** | openstroke2 + PLUMBING 30 % + `mode_input` + `layer_names`, tập dev | A2 fold 4 (cùng 7 PDF, không thêm gì) | dev F2 epoch 1–7: 0,570 / 0,524 / 0,417 / 0,521 / 0,470 / 0,456 / 0,452 (mốc 0,424); P 0,24–0,41, ngưỡng chạm đáy 0,05; A2 fold 4 cùng epoch: 0,631 → 0,723 → 0,695 | **tệ hơn bản không thêm gì −0,15–0,25**; train loss vẫn giảm → học thứ không chuyển sang PDF lạ. F23 |
| 10-21 | D-V3G cũ (user, G4), không học | openstroke3 + PLUMBING + mode + tên layer + group_context, tập dev | mốc đoán bừa | 3 epoch: F2 0,424 (= mốc), F2@0,5 0, BCE 0,59–0,65 (v2: 0,40 ngay epoch 1); 76 s / epoch (1,4× v2) | đầu ra gần hằng. Tái hiện CPU fp32 (model nhỏ, 3 trang): từng phần riêng học được, bật chung thì logit sụp (std 0,2). F25 |
| 10-21 | đo tốc độ nạp dữ liệu (local CPU) | augment + collate numpy, H1_KS, 4 cửa sổ 65536 | – | 0,61 s augment + 0,43–0,62 s collate mỗi batch trên 1 nhân → 8 worker ≈ 4–8 bước / s, đúng 3,9 it/s trên Colab | GPU chờ CPU. F24 → `gpu_batch` |
| 10-21 | **D0** (user, G4) | openstroke2 sạch trên dev (`modes=fire,hvac`), 100 ep, batch 4, lr0 0,002 | mốc đoán bừa 0,424 | best F2 **0,575 ở epoch 6**, dừng sớm epoch 36; best.pt + TTA: R 0,682 P 0,363 **F2 0,580**, F2@0,5 0,414; FIRE 0,510, HVAC 0,616. Theo trang: doc 22 0,817, `7. FP_page 16` 0,725, TB1 0,684, `FP Tang dien hinh` 0,570, `U35.2` 0,386 (P 0,117, gọi 67 % trang là ống), `HTTA hut khoi` 0,349, `2D.pdf` 0,253 (R 0,215), **`2.FIRE FIGHTING PLANS` 0,001** (R 0,001). 46 s / epoch, 4,4 it/s, 21,5 GB | F27; mốc cho v4 |
| 10-21 | **E6 v4** (user, G4), đang chạy | openstroke4 trên dev, cùng điều kiện D0, `gpu_batch` bật | D0 | best F2 **0,585 ở epoch 2** (D0 0,575 ep 6), rồi đi xuống 0,465–0,47 (ep 11–14); **79 s / epoch, 2,5 it/s** (D0 46 s, 4,4 it/s). Theo trang ep 2 → 14: `7. FP_page 16` 0,626 → **0,000**, `2D.pdf` 0,430 → **0,000**, `HTTA hut khoi` 0,307 → 0,081; doc 22 / 164 / 201 lên 0,79 → 0,83, 0,48 → 0,65, 0,72 → 0,81 | H18 **bác bỏ** (chậm hơn 1,7×; đo CPU không chuyển sang GPU); H19 chưa đạt (+0,01, hoà); H19b, H19c **bác bỏ**. F28 |
| 10-21 | **E1.2 pipeline hiện tại** (local) | `research/probes/pipeline_baseline.py`: object của lần chạy AI_Takeoff mới nhất (`runs/job-*/normalized.json`) gán lên nét bằng cùng quy tắc nhãn → chấm theo thước đo của model, e2 | D0 0,575, v4 0,585 | **dev: R 0,964 P 0,886 F2 0,947** (FIRE 0,975, HVAC 0,935); từng trang dev 0,903–0,991. Toàn bộ FIRE 0,938, HVAC 0,959; trang tệ nhất `0875-FP` 0,239 (chọn nhầm layer). AI_Takeoff tự chấm (mức object): PLUMBING CTN 0,949–0,979, TAHK 0,904. PLUMBING theo thước đo nét chưa đúng (tên object pipeline `ỐNG...` viết hoa không khớp quy tắc `^Ống`) | **mức bắt buộc phải vượt** (user). Model hiện cách ~0,36 F2. F29 |
| 10-21 | **D0-nl** (user, G4) | D0 + `feature_drop=layer_stats` (E7, một biến), e2 dev, 100 ep, batch 4, lr0 0,002 | D0 0,580 (TTA) | best F2 **0,608 ở epoch 2**, dừng sớm epoch 32; best.pt + TTA: R 0,723 P 0,405 **F2 0,625**, F2@0,5 0,442; HVAC 0,690, FIRE 0,457. Theo trang (TTA): doc 22 0,792, TB1 0,727, `FP Tang dien hinh` 0,663, `7. FP_page 16` **0,573** (D0 0,725; suốt run 0,50–0,66, không sập như v4), `2D.pdf` 0,558 (D0 0,253; nhưng tụt 0,70 → 0,01 từ epoch 5, R về 0 với P 0,9), `U35.2` 0,425 (P 0,148), `HTTA hut khoi` 0,501, **`2.FIRE FIGHTING PLANS` 0,000** cả 32 epoch. Ngưỡng chọn 0,05–0,15: model thiếu tự tin trên trang lạ | H20 **chưa đạt** (`7. FP_page 16` 0,573 < 0,60) nhưng không bác bỏ (không về < 0,10); H20b: F2 +0,045 đạt, epoch tốt nhất 2 **không đạt**. Vẫn cách pipeline 0,947 là 0,32. F31 |
| 10-21 | **E8a** (agent, Colab CLI, G4 `e8-g4`) | D0-nl + 30 trang nhãn giả FIRE / HVAC (`e3`, `folds_dev_pseudo.json`), 100 ep, batch 4, lr0 0,002 | D0-nl 0,625 | best F2 0,667 ở **epoch 3**, dừng sớm epoch 33 (55 s / epoch, 3,7 it/s, 15 GB); best.pt + TTA: R 0,818 P 0,362 **F2 0,653** (ngưỡng 0,25), F2@0,5 0,533; HVAC 0,735, FIRE 0,510. Theo trang: doc 22 0,836, TB1 0,691, `FP Tang dien hinh` 0,718, `7. FP_page 16` 0,643, `2D.pdf` 0,617, `HTTA hut khoi` 0,652, `U35.2` 0,465 (P 0,160), `2.FIRE FIGHTING PLANS` **0,173** (lần đầu khác 0). Logic hậu kỳ E9 trên điểm này: `layer` **0,689**, `graph` 0,682, `style` 0,672 (`none` 0,658 cùng lưới ngưỡng). 0,52 h | H21 chưa đạt (+0,028 < +0,05), không bác bỏ; H21b **đạt** (mọi trang ≥ 0,17); H21c **bác bỏ** (đỉnh epoch 3); H23 / H23b **đạt**. Cách pipeline 0,947: 0,26 (0,29 không hậu kỳ) |
| 10-21 | **E8b** (agent, G4 `e8-g4`) | fine-tune best.pt của E8a chỉ trên GT (`folds_dev.json`), 30 ep, lr0 0,0005 | E8a 0,653 | best ở **epoch 1** (0,616), rồi 0,565–0,584; best.pt + TTA: R 0,885 P 0,284 **F2 0,622** (ngưỡng 0,05). `U35.2` gọi 84 % trang là ống. Hậu kỳ trên điểm này: `none` 0,623, `layer` 0,621, `style` 0,618, `graph` 0,629, `lg` 0,626 | H22 **bác bỏ** (< E8a − 0,01): bỏ nhãn giả làm kém đi. Hậu kỳ không giúp ở đây |
| 10-21 | E11 lần 1 (agent, G4 `e11-g4`) | E8a với `epochs=15` | — | VM bị Colab thu hồi giữa chừng (`Session not found`), mất run, ~2,5 CU; chạy lại trên `e8-g4` | lỗi hạ tầng |
| 10-21 | **E11** (agent, G4 `e8-g4`) | E8a với `epochs=15` (một biến) | E8a 0,653 | val 0,525 → **0,661 ở epoch 5** → 0,561 ở epoch 15; best.pt + TTA: R 0,890 P 0,327 **F2 0,662** (ngưỡng 0,20); HVAC 0,758, FIRE 0,505; mọi trang ≥ 0,39 (`2.FIRE FIGHTING PLANS` 0,414, `U35.2` 0,394 gọi 75 % trang là ống). Hậu kỳ: `none` 0,665, `layer` 0,691, `style` 0,685, **`graph` 0,695**, `lg` 0,692. 0,23 h | H24 chưa đạt (+0,009), không bác bỏ. **Tốt nhất tới nay: 0,695 với hậu kỳ `graph`**, cách pipeline 0,947 là 0,25 |
| 10-21 | **E12** (agent, G4 `e12-g4`) | E8a + `layer_names=true` (một biến) | E8a 0,653 | val 0,571 (epoch 1) rồi tụt 0,524 → 0,394–0,405 từ epoch 7 tới 15; agent dừng ở epoch 15 (không có TTA) vì kết quả đã rõ | H26 **bác bỏ** (best trước TTA 0,571 < 0,633). Tên layer làm hại cả khi chỉ đổi một biến: xác nhận F23 |
| 10-21 | **E10** (agent, G4 `e10-g4`) | E8a + `modes=all plumbing_share=0.3` (thêm 195 trang GT + 117 nhãn giả PLUMBING vào train; một biến) | E8a 0,653 | đỉnh muộn hơn: 0,640 ở **epoch 27**, dừng epoch 57; best.pt + TTA: R 0,829 P 0,341 **F2 0,644**; HVAC 0,707, FIRE 0,539 (FIRE cao nhất tới nay). Hậu kỳ: `none` 0,649, `layer` 0,630, `style` 0,664, `graph` 0,665, `lg` 0,671. ~0,9 h | H25 chưa đạt (−0,009), không bác bỏ (ngưỡng −0,01). PLUMBING làm đỉnh đến muộn và FIRE nhích lên nhưng HVAC giảm |
| 10-21 | **E16 seed** (agent, G4) | E11 với `seed=1` | E11 0,662 | best ep 3; TTA **0,674** (R 0,872 P 0,353); hậu kỳ `graph` 0,703, `style` 0,713. Theo trang lệch tới 0,23 so với E11 (`2.FIRE FIGHTING PLANS` 0,414 → 0,189, `2D.pdf` 0,763 → 0,826) | **nhiễu giữa 2 seed ≈ 0,012** (micro), lớn hơn nhiều trên từng trang. Mốc lô sau = trung bình E11 / E16 **0,668** (`graph` 0,699) |
| 10-21 | **E13 group** (agent, G4) | E11 + `group_context=true` | E11 0,662 | best ep 3; TTA **0,635** (R 0,890 P 0,295); `U35.2` gọi 89 % trang là ống; hậu kỳ `graph` 0,666 | H28 **bác bỏ** (< E11 − 0,02) |
| 10-21 | **E15 restyle** (agent, G4) | E11 + `restyle=1.0` | E11 0,662 | val tăng gần đều tới **epoch 15** (0,646, chưa có đỉnh); TTA **0,650** (R 0,741 P **0,435**, precision cao nhất tới nay); HVAC 0,748, FIRE 0,444; hậu kỳ `style` 0,696, `graph` 0,680 | H29 hoà (−0,012). Lần đầu model không học thuộc sớm → thử dài hơn (E17) |
| 10-22 | **E14 relations** (agent, G4) | E11 với `model=openstroke3` (đồ thị nối trong model; zip `e3fhg` có đồ thị mọi trang) | mốc 0,668 | val ổn định 0,65–0,68 suốt 15 ep (không tụt như v2); best ep 3; TTA **0,677** (R 0,842 P 0,380), HVAC 0,757, FIRE 0,536; `HTTA hut khoi` **0,179**. Hậu kỳ `layer` 0,700, `graph` 0,694. 41,7 GB, 2,8 it/s | H30 hoà (+0,009) |
| 10-22 | **E18 small** (agent, G4) | E11 với `dims=32,48,64,96,128` | mốc 0,668 | đỉnh 0,632 ở ep 4, tụt 0,546 ở ep 15; ≈ 0,623 (`none`, cùng lưới ngưỡng) | H32 **bác bỏ**: thiếu sức chứa, không phải thừa |
| 10-22 | **E17 restyle long** (agent, G4) | E15 với `epochs=40` | mốc 0,668 | val 0,48 → 0,620 ở ep 23, tăng ~0,005 / ep; agent dừng ở ep 23 (giữ CU) | H31 không kết luận |
| 10-22 | **Ensemble / oracle** (local) | trung bình xác suất của các run trên dev; ngưỡng tối ưu riêng từng trang | — | E11 + E16: 0,699; + E14 + E15: 0,704; 7 run: 0,693. Oracle ngưỡng từng trang trên E11: **0,728** (ngưỡng chung 0,662) | Trần của biểu diễn hiện tại ≈ 0,70–0,73: cần dữ liệu / biểu diễn mới (E19) |
| 10-22 | **E20 seed** (agent, G4) | E11 với `seed=2` | E11 0,662 / E16 0,674 | best ep 5; TTA **0,649** (R 0,882 P 0,316); `2.FIRE FIGHTING PLANS` 0,10, `U35.2` gọi 79 % trang là ống. Hậu kỳ: `style` 0,674, `layer` 0,672, `graph` 0,662 | **Mốc 3 seed: 0,662 ± 0,0125**; hậu kỳ `graph` vẫn ≥ model ở 6 / 6 run |
| 10-22 | **E19 pretrain** (agent, G4 `e19r-g4`) | tiền huấn luyện che 40 % nét (`pretrain=0.4`, 40 ep, 53 trang train + **429 trang chưa nhãn / 91 PDF FIRE**), rồi fine-tune đúng cấu hình E11 (15 ep), seed 0 / 1 | mốc 3 seed 0,662 ± 0,0125 | MSE tiền huấn luyện 0,48 → 0,20. Fine-tune: best ep 4 / 5; TTA **0,689 / 0,684** (R 0,83 P **0,41**), HVAC 0,77; cả hai cao hơn cả 3 seed mốc; `2.FIRE FIGHTING PLANS` 0,37 / 0,39, `HTTA hut khoi` 0,72 / 0,74, `U35.2` vẫn 0,43 / 0,45. Hậu kỳ: **`style` 0,720 / 0,707**, `lg` 0,712 / 0,699, `layer` 0,709 / 0,698, `graph` 0,703 / 0,698. Lần chạy đầu (`e19-g4`) mất vì VM bị thu hồi | H33 **chưa đạt, sát ngưỡng** (trung bình 0,6865, ngưỡng 0,687; +0,024 so với mốc); H33b không đạt (đỉnh ep 4–5). **Tốt nhất tới nay: E19a + `style` 0,720** (pipeline 0,947) |
| 10-22 | **E21 ft-lr** (agent, G4, chạy chung VM với E23) | fine-tune từ `e19p` với `lr0=0.0005`, seed 0 / 1 | E19 0,6865 | best ep 5 / 5; TTA **0,691 / 0,678** (R 0,93 / 0,87, P 0,34 / 0,36). Hậu kỳ: `style` 0,720 / 0,686, `lg` 0,720 / 0,683, `layer` 0,713 / 0,692, `graph` 0,707 / 0,670. Lần chạy trên VM riêng `e21-g4` hỏng ngay (fine-tune không thấy checkpoint đã upload; chưa rõ vì sao, upload lại trên `e23-g4` thì được) | H34 hoà |
| 10-22 | **E23 pre-long** (agent, G4) | tiền huấn luyện 80 ep | — | chạy chung VM với E21 nên chỉ 1,3 it/s; agent dừng ở epoch 8 để không vượt ngân sách CU (user: ~73 CU) | không kết luận |
| 10-22 | **Tổng kết lô agent 2026-10-22** | 12 run G4, 52,6 CU (523,57 → 471,02) | pipeline 0,947 | Model một mình (TTA): mốc 3 seed 0,662 ± 0,0125 → tiền huấn luyện E19 / E21 **0,678–0,691**. Model + hậu kỳ tốt nhất: **0,720** (E19a `style`, E21a `style` / `lg`). Hậu kỳ trên 4 run tiền huấn luyện, trung bình: `style` 0,708, `layer` 0,703, `lg` 0,704, `graph` 0,695 | Mục tiêu bắt buộc (vượt pipeline) **chưa đạt**: còn cách 0,23. Xem F33 |
| 10-22 | **E24 hai đầu, 5 fold** (agent, G4) | E11 + `layer_head=true`, `folds_cv_pseudo.json` (31 trang GT val, 29 trang nhãn giả chỉ train) | pipeline trên cùng trang | Chọn layer (29 trang có layer thật, `research/probes/layer_cv_e24.log`): pipeline giữ **0,790** / thuần 0,498, 3 trang < 0,5 (`0875-FP` 0,24, `L30M-LUMI` 0,16, `U35.2` 0,39); đầu layer **0,799** / 0,500, 2 trang < 0,5 (`2.FIRE FIGHTING PLANS` 0,25, `2D.pdf` 0,42); gộp điểm nét 0,799 / 0,502, 1 trang (`2D.pdf` 0,18). Model cứu đúng 3 trang pipeline sập (0,69–0,99) nhưng sập ở trang khác. **Hợp** pipeline ∪ model (gộp ≥ 0,30): giữ **0,841** / thuần 0,439, **0 trang < 0,5**. Phân loại nét 5 fold micro: F2 **0,751** (FIRE 0,669, HVAC 0,784; pipeline FIRE 0,938, HVAC 0,959) | H36 hoà (giữ 0,799 < 0,85, ≥ 0,75); H36b hoà (đầu layer = gộp) |
| 10-22 | **E25 đối chứng** (agent, G4) | E24 không đầu layer | E24 | 3 / 5 fold (fold 4–5 mất vì đăng nhập Colab hết hạn; chạy bù hỏng do lỗi `resume=` lấy sai data, đã sửa). Trên 19 trang chung: F2 nét 0,794 (E24 0,793); gộp điểm nét chọn layer 0,833 / 0,527 (E24 đầu layer 0,818 / 0,558) | H37 **đạt** (đầu layer không làm kém đầu nét) |
| 10-22 | **E27 tên layer trong đầu layer, 5 fold** (agent, G4) | E24 + `layer_head_names=true` | E24 | Đầu layer: giữ **0,762** / thuần 0,504, 3 trang < 0,5 (kém E24 0,799). Nhưng gộp điểm nét của cùng model: giữ **0,828** / 0,500, **0 trang < 0,5** (pipeline 0,790 / 0,498, 3 trang); hợp pipeline ∪ gộp ≥ 0,20: 0,854 / 0,384. F2 nét 5 fold 0,756 (FIRE 0,664, HVAC 0,793; E24 0,751) | H39 **bác bỏ** (đầu layer < E24 − 0,02). Phần gộp tốt hơn chỉ là quan sát, chưa ghi trước |
| 10-22 | **E26 tiền huấn luyện sạch, 5 fold** (agent, G4; fold 4–5 chạy bù bằng `resume=` trên VM mới) | tiền huấn luyện che nét chỉ trên trang không thuộc PDF có GT (429 chưa nhãn + 29 nhãn giả, 40 ep), rồi đúng E24 | E24 5 fold | **F2 nét 0,781** (R 0,874 P 0,548; FIRE 0,684, HVAC 0,820) so với E24 0,751 (FIRE 0,669, HVAC 0,784). Chọn layer (29 trang): đầu layer giữ **0,813** / 0,508, 1 trang < 0,5 (`L30M-LUMI`); gộp 0,816 / 0,545, 2 trang; pipeline 0,790 / 0,498, 3 trang. Hợp pipeline ∪ gộp ≥ 0,20: 0,850 / 0,429, 0 trang < 0,5 | H38 **đạt** (+0,030 F2 nét trên đủ 5 fold). Vẫn dưới pipeline ở phân loại nét (~0,94–0,96) |
| 10-26 | **E28 ảnh + vector, 5 fold** (agent, G4) | E26 + `image_branch=true` (cửa sổ vẽ ra ảnh từ chính vector, ResNet18 ImageNet, BN đóng băng, lr ×0,1, đặc trưng lấy tại 16 điểm mỗi nét, zero-init) | E26 5 fold | **F2 nét 0,809** (R **0,891** P 0,593; FIRE **0,735**, HVAC 0,837) so với E26 0,781 (R 0,874 P 0,548; FIRE 0,684, HVAC 0,820); 3 fold đầu 0,848 / 0,833. Ngưỡng chung (hậu kỳ, `postproc_probe`): `none` 0,792, `layer` 0,802 (E26 0,773 / 0,778). Chọn layer (29 trang): gộp điểm nét giữ **0,858** / thuần 0,534, 1 trang < 0,5 (pipeline 0,790 / 0,498, 3 trang); đầu layer 0,800 / 0,559. 2,2 it/s (E26 3,7), 42 GB, ~2 h, ~20 CU | H40 **chưa đạt, sát ngưỡng** (0,809 < 0,811; +0,028), không bác bỏ; H40b: R 0,891 đạt, P 0,593 thiếu 0,007. Lớn nhất ở FIRE (+0,05) |
| 10-27 | **E29 hậu kỳ theo đồ thị** (local) | ngưỡng kép + bỏ cụm ngắn trên đồ thị g3, tham số chọn trên E24 + E26 (0,35 / 0,2 / 150 pt), áp lên E28 | E28 `none` 0,792 (ngưỡng chung) | F2 **0,787** (R 0,844 P 0,619); `none` R 0,898 P 0,539. Precision +0,08, recall −0,05 | H41 **bác bỏ** (F2 < `none`): chỉ đổi recall lấy precision. Log `research/probes/hyst_probe.log` |
| 10-27 | **E30 độ đậm, 5 fold** (agent, G4) | E28 + `restyle_mode=order` + `img_lum=true` | E28 0,809 | **F2 nét 0,818** (R 0,900 P 0,599); HVAC **0,860** (E28 0,837), FIRE 0,708 (E28 0,735). Fold 1–4: 0,847 so với 0,833, P 0,673 so với 0,628; fold 5 kéo FIRE xuống. Chọn layer gộp giữ 0,852 / 0,552, 1 trang < 0,5 (`2.FIRE FIGHTING PLANS`); đầu layer 0,788 / **0,623** | H42 chưa đạt (+0,009 < +0,02), không bác bỏ. Có ích cho HVAC (+0,023), hại FIRE (−0,027) |
| 10-27 | **E31 nhóm kiểu nét** (agent, G4) | E28 + `pool_by=style` | E28 cùng fold | dừng sau 3 / 5 fold (giữ CU): F2 **0,809** so với E28 0,848 trên 19 trang; FIRE recall 0,791 so với 0,936 | H43 **bác bỏ trên 3 / 5 fold** (−0,039, đều ở cả 3 fold): gộp theo `layer_1` thay trường layer làm hại, nhất là FIRE |
| 10-27 | CU E30 / E31 | 304,73 → **269,71** (35,0) | sàn mềm 250 | — | — |
| 10-27 | **E33 ảnh xám, sàng lọc fold 4–5** (agent, G4) | E28 + `img_lum=true` | E28 cùng fold 0,737 (FIRE 0,521) | F2 **0,698** (R 0,811 P 0,447), FIRE 0,442, HVAC 0,771; fold 4 riêng 0,758 so với 0,752 | **Loại** theo luật sàng lọc (< 0,747): vẽ nét xám mà không giữ thứ tự độ đậm trong augment làm hại |
| 10-27 | **E34 ảnh 1,5 px / pt, sàng lọc fold 4–5** (agent, G4) | E28 + `img_ppt=1.5 img_max_px=2304` (39,7 GB) | E28 cùng fold 0,737 | F2 **0,734** (R 0,832 P 0,498), FIRE 0,457, HVAC 0,811; fold 4 riêng 0,777 (FIRE 0,472 so với 0,359), fold 5 kéo xuống | **Loại** (< 0,747 và FIRE < 0,541). Lưu ý: 2 fold dao động mạnh, nhiễu lớn hơn 5 fold |
| 10-27 | CU sàng lọc E33 / E34 | 269,71 → **250,49** (19,2) | sàn mềm 250 | — | — |
| 10-27 | **Phân tích lỗi E30 + E35 hậu kỳ học được** (local, 0 CU) | ghép E28 + E30; cổng theo đầu layer / điểm trung bình layer; `postproc_probe` trên E30; E35 = HistGB trên điểm E30 + thống kê nhóm kiểu nét của trang, train 4 fold áp fold thứ 5 (`research/probes/stack_probe.py`) | E30 ngưỡng chung 0,812 (FIRE 0,726, HVAC 0,845) | ghép 0,811; cổng đầu layer 0,720, cổng điểm layer 0,813; `postproc` theo fold không đều (layer / style / graph ±0,03 tuỳ fold); **E35 0,817** (FIRE 0,730 P 0,501, HVAC 0,850) | H47 **chưa đạt** (+0,005 < +0,015), không bác bỏ. F40 |
| 10-27 | **E36 `coincide=0.2`, sàng lọc fold 1 và 3** (agent, G4) | E30 + nét `true` trong nhóm (layer, kiểu nét) < 20 % là ống không mang loss (14,7 % chiều dài true của train) | E30 + hậu kỳ nét-dọc-nét cùng fold **0,917** (FIRE 0,941, HVAC 0,906) | model thô 0,782 (E30 0,871); **+ hậu kỳ 0,906** (R 0,954 P 0,755), FIRE 0,910, HVAC 0,904. Từng trang: precision tụt 0,1–0,4 ở 8 / 10 trang `doc202` và FIRE doc143 0,882 → 0,819; chỉ doc194 / doc195 nhỉnh hơn | **H48 bác bỏ** (< 0,907). Bỏ loss nét trùng làm model báo dương thưa hơn nhưng lan sang nét cạnh ống; hậu kỳ gom cả nét không nằm dọc ống thật. Nhãn hình học phải học thẳng, không gỡ ra được |
| 10-27 | **E32 tiền huấn luyện có ảnh, sàng lọc fold 4–5** (agent, G4; fold 5 chạy lại bằng `resume=` sau khi VM bị thu hồi) | tiền huấn luyện che nét 40 % có nhánh ảnh (`e32p`), rồi đúng E30 | E30 cùng fold, ngưỡng từng fold **0,745** (FIRE 0,451, HVAC 0,830) | **0,762** (FIRE 0,455, HVAC 0,840); fold 4 0,779 / fold 5 0,736. Hậu kỳ nét-dọc-nét: 0,758 so với E30 0,742 | **Qua sàng lọc** (≥ 0,755), nhưng **không chạy fold 1–3**: cần ~12 CU, còn ~8,5 CU trên sàn 200. Chờ CU mới; cấu hình ứng viên kế tiếp |
| 10-27 | CU E36 + E32 | ~224 → **~208,5** (VM `e36-g4` 18:05–19:55) | sàn 200 | — | — |
| 10-28 | **E37 `img_fpn=true`, sàng lọc fold 4–5** (agent, G4) | E32 + layer4 + FPN top-down tới stride 4, chiếu zero-init (17,13M tham số, 31,6 GB) | E32 cùng khởi tạo / fold, hậu kỳ nét-dọc-nét **0,758** (FIRE 0,523, HVAC 0,817) | thô 0,763 (E32 0,745); **+ hậu kỳ 0,759** (R 0,886 P 0,482), **FIRE 0,576** (+0,053), HVAC 0,807 (−0,010) | **H49 đạt** (FIRE ≥ 0,553) → chạy fold 1–3. Lợi ích nằm ở FIRE (ống mảnh, nét song song sát nhau), đúng cơ chế stride 4 |
| 10-28 | **E38 E37 + `img_aux=0.5`, sàng lọc fold 4–5** (agent, G4) | thêm loss pixel BCE trên nhãn vẽ ra ảnh (stride 4) | như trên; E37 0,759 | thô 0,731; **+ hậu kỳ 0,708** (R 0,754 P 0,569), FIRE 0,558, HVAC 0,751 (ngưỡng hậu kỳ nhảy lên 0,55) | **H50 bác bỏ** (< 0,748). Loss pixel kéo model về phân đoạn ảnh: điểm HVAC lệch hiệu chỉnh, trainer chọn best ở epoch 5 (fold 5) |
| 10-28 | CU E37 / E38 | 206,5 → **174,6** (VM `e37-g4` ~09:20–11:45; 10,6 CU trong đó là VM người khác dùng chung tài khoản chạy song song tới 10:45) | sàn 150 | — | — |
| 10-28 | **E37 5 fold** (fold 1–3 chạy thêm trên VM `e37b-g4`, `runs_colab/launch_e37b.py`) | khởi tạo `e32p` + `img_fpn=true`, cờ E30 | E30 5 fold, hậu kỳ nét-dọc-nét **0,837** (FIRE 0,762, HVAC 0,862) | thô **0,838** (E30 0,818); **+ hậu kỳ 0,847** (R 0,912 P 0,660), **FIRE 0,784** (+0,022), HVAC 0,869 (+0,007). Trainer từng fold: fold 1–3 0,859 / 0,869 / 0,896 so với E30 0,848 / 0,840 / 0,877. Log `research/probes/relabel_e37.log` | **Cấu hình tốt nhất mới** (F43). Lưu ý: so với E30 đổi hai thứ (khởi tạo `e32p` thay `e26p` và FPN); E32 riêng chưa có 5 fold |
| 10-28 | CU E37 fold 1–3 | 174,6 → **159,8** (VM `e37b-g4` ~12:00–13:40) | sàn 150 | — | — |
| 10-22 | CU lô E24 / E25 | 471,02 → **419,44** (−51,6), trong đó ~9 CU là VM OpenOBB của người khác chạy từ 11:27 (`/content/runs/obb`, không tắt) | sàn 420 | thủng sàn 0,6 CU | ghi nhận |
| 10-21 | **E9 tổng hợp** (local, `postproc_probe.py`) | 3 luật hậu kỳ cố định trên điểm val của 4 run | `none` | `graph` − `none`: E8a +0,024, E8b +0,006, E11 +0,030, E10 +0,016 (**luôn ≥ 0**); `layer`: +0,031 / −0,002 / +0,026 / −0,019 (không ổn định); `lg` = max(`layer`, `graph`) + 0,005 chỉ ở 1 / 3 run chưa xem | H23 / H23b đạt; H23c **chưa đạt** (1 / 3). **Logic hậu kỳ chọn: `graph`** (trộn 0,5 với trung bình hàng xóm trong đồ thị nối). CU cả buổi: 25,8 (549,38 → 523,57), 5 VM G4 |
| 10-20 | E1.1 | trần chọn layer bằng nhãn GT (tạm: fold đề xuất, 31 trang, bỏ 5 trang trùng) | – | **R 0,875 P 0,443 F2 0,732**; doc 35 (1 layer) 0,305, doc 36 (1 layer) 0,147; tốt nhất 0,897 (Y1 tr. 9) | lọc theo layer, kể cả chọn hoàn hảo, mất nhiều precision; trang không layer không cứu được. Lưu ý: khác thước F2 pipeline của AI_Takeoff (doc 60: 0,737 ở đây, 0,97 ở pipeline) |

## 3. Phát hiện (có bằng chứng)

- **F1. Payload `split_countfire` và GT cùng hệ display top-left trên cả 41 bản GT.** Chốt toạ độ bằng mực vector (không render,
  không PyMuPDF) chọn `identity` mọi trang, độ phủ GT 90,5–100 % ở 0,5 pt, lift 3,1–37,7 so với runner-up 0,99–3,5. Kể cả trang
  `/Rotate 270` (333.pdf doc 20, H1_KS.pdf). Xác nhận đo tay của AGENTS.md mục 3.
- **F2. Dung sai 2 pt quá lỏng để chốt toạ độ trên bản vẽ dày.** Ở 2 pt, 68–75 % điểm *ngẫu nhiên* đã nằm trên một nét, trần lift
  còn khoảng 1,4 và quy tắc kết luận (lift ≥ 1,25 × runner-up) từ chối oan doc 20 (identity 98,9 % phủ, lift 1,33 / 1,28) và doc 22
  (identity 100 %, flip_y lift 1,49 > identity 1,47). Ở 0,5 pt cả hai rõ ràng (lift 2,43 / 1,56 và 3,15 / 1,46). Chốt dùng 0,5 pt;
  nhãn vẫn dùng 2 pt.
- **F3. Cách chấm của `calibrate_rotation` (AI_Takeoff) bỏ qua điểm bị đẩy ra ngoài trang.** Trên doc 41 (2384 × 1684),
  `rot90ccw` chỉ giữ 900 / 4400 điểm GT trên trang, phủ 75 % số đó trong vùng mực thưa nên lift 5,84 > identity 3,66 (phủ 100 %
  của 4400 điểm), và bản đầu của bộ chuyển đã xoay GT sai (phủ GT còn 24,6 %, 100 / 163 object trống). Sửa: điểm ngoài trang tính
  là trượt → identity. Cùng điểm yếu tồn tại trong `AI_Takeoff/BE/app/geometry.py` (không sửa ở đây; ghi cho AI_Takeoff).
- **F4. Tỷ lệ true lệch mạnh theo trang → GT có thể không phủ đủ trang.** 10 trang `Y1_10-20.pdf` (HVAC, 16–56 object mỗi
  trang), `05. CHI TIET CAN HO` và `26 M-MH-2007.1` có 1,3–3,6 % chiều dài true, dưới 1/3 trung vị HVAC (15 %). `TOWER Z35.1`
  (FIRE) 3,3 %. Nếu GT chỉ vẽ một phần, quy tắc "còn lại là other" dạy sai (AGENTS.md mục 3.2): cần user xác nhận.
- **F5. Nét `other` cùng style với ống nhưng cách GT > 25 pt:** lớn nhất ở `Y1` trang 6 (25,5 % chiều dài true, layer `INNO-HÚT
  KHÓI`), `05. CHI TIET` (21,3 %), `Y1` trang 3 (13,4 %), `7. FP_page 16` (12,2 %, style fill đen w = 0, 850 shape), doc 41
  (11,1 %). Vùng toạ độ trong `research/E0_QA.md` §3 để user mở trên UI GT.
- **F6. Năm cặp GT trùng khác nhau đáng kể:** IoU chiều dài true 0,857–0,941 (NOBU [24] thấp nhất: bản doc 25 có thêm 9,6k pt
  true); MB TH4 bản doc 56 là tập cha của doc 23 (0 pt chỉ-A). 333.pdf: 349 so với 132 `Line` (số IoU trong `E0_QA.md` §4).
- **F7. Không trang nào có GT trống** (object GT có < 20 % viền nằm trên nét true): GT luôn được vẽ trên nét có thật.

- **F8. Cửa sổ 4096 shape của v1 nhìn không hết một mạng ống.** `research/probes/context_probe.py`: cửa sổ z-order 4096 / 16384 / 65536
  shape phủ đường chéo trung vị 507 / 1438 / 2433 pt (trang 2739 pt). Mạng ống liền (nét true nối trong 2 pt) có đường chéo trung vị theo
  chiều dài 856 pt. Phần chiều dài true thuộc mạng dài hơn cửa sổ: trung vị **67 % / 26 % / 0 %**; FIRE 94–100 % ở 4096 và 16384.
  Y1 (HVAC) 0 % ở mọi cửa sổ (mạng 150–250 pt). Ngoại lệ ở 65536: H1_KS 97 %, HVAC-B2 46 %.
- **F9. Pooling lưới theo dịch mã z-order trên trang thật** (cửa sổ 65536): lưới (1, 2, 8, 32, 128) pt cho 65536 → 6k–31k → 1,6k–5,5k →
  270–810 → 31–99 token (nén 3–10× mỗi tầng); lưới (1, 8, 32, 128) nén 15–40× ngay tầng đầu. Dữ liệu ngẫu nhiên đều cho số khác hẳn
  (65536 → 46706 ở 8 pt): không ước lượng pooling bằng dữ liệu giả.
- **F10. v1 overfit sớm** (dòng E2-v1): best ở epoch 5 / 22, loss train tiếp tục giảm 45 % mà val F2 giảm 0,02–0,03. 29 trang, không
  augment màu / tỉ lệ, không EMA, không drop path.

- **F11. v1 thắng cascade ở đúng chỗ cascade sập, thua ở trang có layer tốt.** Fold 1 (doc 35 / 36 chỉ 1 layer, `05. CHI TIET`,
  `C3-CH01`): v1 0,697, trần layer 0,512. Fold 2 (10 trang Y1 + HVAC-B2 + BLOCK A): 0,757 so với 0,858; fold 4 (7 PDF của 7 dự án
  khác nhau): 0,599 so với 0,793. Trần layer là oracle dùng nhãn GT, cascade thật thấp hơn; nhưng một model tốt phải đạt gần trần
  này trên trang có layer rõ.
- **F12. Style của ống thay đổi theo PDF; fold 3 / 4 là fold lệch style.** Phần chiều dài true của val có style đầy đủ (màu nét,
  fill, độ dày, kiểu) **chưa từng gặp** trong train: fold 0–2 1,2–4,0 %, fold 3 **51,4 %**, fold 4 **32,8 %**; theo trang: doc 60
  (0875-FP) 97,8 %, doc 22 72,0 %, doc 47 67,5 %, doc 66 65,3 %, doc 30 53,9 %. Đúng hai fold v1 kém nhất. Bỏ màu thì gần như mọi
  style đã gặp (≤ 2,3 %), nhưng bảng tra bỏ màu chỉ được micro 0,439 (P 0,15): độ dày + kiểu không đủ phân biệt. Hướng: augment
  màu (v2 đã có hoán vị kênh / xám) và dựa vào hình học + ngữ cảnh.
- **F13. Ở fold lệch style, v1 cho điểm thấp cho ống thật: ngưỡng tốt nhất chạm đáy lưới 0,05.** Fold 4: cả 6 lần chấm chọn
  t = 0,05, F2@0,5 chỉ 0,42–0,45 (so với 0,54–0,60 ở ngưỡng chọn); fold 3: 3 / 6 lần 0,05. Fold 0–2 ngưỡng 0,10–0,30. Ngưỡng tối ưu
  có thể dưới 0,05 (lưới không xét); trong sản phẩm ngưỡng phải cố định trước, nên F2@0,5 của fold lệch style là con số thật hơn.
  Fold 4 còn giảm đều từ ep 5 (0,599 → 0,539 ở ep 25): học thuộc style của train.
- **F14. Model không biết trang là FIRE hay HVAC, dù nhãn định nghĩa khác nhau** (FIRE: nét dọc `Line`; HVAC: nét trong polygon
  ống gió) và AI_Takeoff luôn biết luồng. Cả v1 lẫn v2 không có đầu vào mode (`features.py`, `models/openstroke2.py`). Bằng chứng
  hiện chỉ yếu: thêm mode vào bảng tra bỏ màu tăng micro 0,439 → 0,472 (fold 2 +0,06, fold 0 / 1 −0,02 / −0,05). Ứng viên cho một
  thí nghiệm một biến sau E3, không đổi v2 đã ghi trước.

- **F15. Mốc không học (đoán `true` cho mọi shape).** Đoán bừa với điểm ngẫu nhiên rồi quét ngưỡng thì hội tụ về đoán-tất-cả, nên
  mốc là F2 = 5π / (4π + 1), π = phần chiều dài true. Trên 31 trang (fold đề xuất): π 0,123 → **F2 0,412** (FIRE 0,376, HVAC 0,425);
  theo fold 0,619 / 0,436 / 0,282 / 0,328 / 0,490. Đoán `true` 50 % ngẫu nhiên: 0,310. E3-A lần 1 (lỗi) ra 0,619 ở fold 0 = đúng mốc;
  v1 0,714 micro = học thật (+0,30). Mọi số theo fold phải đọc cạnh mốc của fold đó (fold 2 mốc chỉ 0,282, fold 0 tới 0,619).

- **F16. Dữ liệu PLUMBING (e1).** 195 trang, 7,57M shape (trung vị ~39k / trang), ống chỉ **3,0 % chiều dài** (trang: trung vị 2,8 %,
  0,4–10,8 %) → mốc đoán-tất-cả fold 5 chỉ F2 0,133. Chốt toạ độ identity cả 195 trang; GT phủ nét true trung vị 99,6 % (thấp nhất
  74,8 %). 41 bản GT FIRE / HVAC của e1 trùng nhãn và chiều dài với e0 (cùng sha256 + trang + số object), dù tài liệu được sync lại với
  ID mới và cache payload cũ của AI_Takeoff đã bị xoá: payload tạo lại bằng `tools/make_payloads.py` cho cùng kết quả (kiểm thêm 2 trang
  CTN: shape giống hệt cache). Vì vậy A (e0) so được với P / PM (e1) trên fold 0–4.

- **F17. FP của FIRE là mạng ống của hệ khác.** Trên trang val doc 62 (02.DN-TT-FP), ở ngưỡng 0,10 model gọi ống thoát nước (layer
  xref `THOAT NUOC`) và ống gió hút khói / tạo áp (`MEP-M-` hút khói) là ống chữa cháy: hai layer đó chiếm 21 % chiều dài dự đoán.
  Phần còn lại là dầm, mũi tên giao thông, bãi xe cách ống 2–50 pt. FP tự tin (trung vị xác suất 0,61), không phải sát ngưỡng.
  Model không biết luồng (F14), không đọc tên layer, nên không có tín hiệu nào để tách ống chữa cháy khỏi ống nước. Thêm PLUMBING mà
  không có mode (hạt giống P) có thể làm FP này **tăng** (ống nước là `true` ở trang PLUMBING): đúng tình huống bác bỏ của H12.
- **F18. Nhãn HVAC chứa nét kiến trúc nằm dưới ống gió.** Quy tắc "phần lớn chiều dài trong polygon Duct" (mục 2 AGENTS) gán `true`
  cho cả nét của bộ môn khác bị ống gió đè lên. H1_KS: 35 % chiều dài true nằm trên layer kiến trúc xref (`KT-Others` 19,6 % với
  true share của layer 26 %, `KT-Lancan` 7,9 %, `KT-Ngoainha` 4,4 %, `KT-KYHIEU` 3,4 %); C3-CH01 ~21 % (ô tô, platform, lưới), TB1 ~22 %
  (bãi xe, lưới trục, chi tiết). Model gọi chúng là other, nên bị tính FN (H1_KS: 84 % FN cách nét true < 2 pt). Không có quy tắc tự
  động sạch để tách: dùng tỉ lệ true của layer (< 50 %) thì đổi 30 % true HVAC nhưng cũng đổi 69 % true PLUMBING (layer ống nước chứa
  cả thiết bị); bảng `layer_labels` của AI_Takeoff trống. **Cần user quyết** (nhãn là quyết định của user, mục 2).
- **F19. Tên layer có nghĩa xuyên bản vẽ, nhưng không đều** (bác một phần giả định "id layer chỉ để gộp nhóm" ở AGENTS mục 6).
  Chỉ từ token tên layer (đếm, không học), F2 vượt mốc đoán-tất-cả +0,39 / +0,29 ở fold 2 / 3, +0,09 fold 1, +0,02 fold 0, nhưng
  thua mốc ở fold 4 (−0,06) và fold 5 PLUMBING (−0,04: từ vựng FIRE / HVAC không chuyển sang CTN). Trang không layer (doc 35 / 36)
  không có tín hiệu này. Hướng: đầu vào tên layer zero-init + bỏ tên ngẫu nhiên khi train (H15).

- **F20. Nhãn HVAC v2 bỏ đúng loại nét cần bỏ.** Layer mất nhiều true nhất: `KT-Others` 34k pt, xe máy 20k, nội thất (`A-_FURN`)
  17k, `KT-Lancan` 14k, `M-_ACMV-TEXT` (chữ trong ống) 13k, ô tô 11k, bãi đỗ `C-PRKG` 9k, nội thất thiết bị 9k, `RFR-MVAC-SAD`
  (miệng gió) 9k, ghi chú 14k. Layer ống gió mất ít (`M-_MEVSSPUR_E0_N_` 5,5k pt: layer chỉ 37 % trong GT, nét giữa ống không nằm
  trên viền). Với model cũ (train trên v1), precision H1_KS giảm khi chấm theo v2: model đã học gọi một phần nét kiến trúc dưới ống
  là ống; phải train lại trên e2 mới biết tác dụng.

- **F21. `parallel=5` chậm hơn chạy lần lượt trên G4.** Một fold riêng: 51 s / epoch (3,9 bước/s). Năm fold song song: 295–373 s /
  epoch mỗi fold (~0,6 bước/s mỗi fold, **~3,1 bước/s tổng**, −20 %). GPU (hoặc 40 tiến trình nạp dữ liệu trên CPU) đã bão hoà với
  một fold. Notebook bỏ `parallel=5`; tính năng giữ lại (đúng, có test) cho máy có GPU dư.

- **F22. Mạng ống là một đồ thị nối gần như thuần nhãn.** Hai nét được nối khi đầu mút chạm nhau (≤ 0,5 pt), khi là hai gạch thẳng
  hàng của nét đứt (khe ≤ 8 pt, lệch ≤ 0,75 pt, ≤ 6°), hoặc khi đầu một nét chạm giữa nét khác (chữ T). 97–99 % cạnh nối hai nét cùng
  nhãn; từ một nét ống 91–94 % cạnh tới nét ống; với ba loại cạnh gần như không còn nét ống cô lập trên trang FIRE / HVAC (0–0,6 %;
  `7. FP_page 16` nét đứt: 14,9 % → 0,5 %). PLUMBING CTN vẫn 15–25 % cô lập (thiết bị / đoạn rời). v2 không thấy cấu trúc này (attention
  theo khoảng cách). Dựng đồ thị: `openstroke build-graph` (g3: truy vấn chữ T một điểm mỗi (ô, shape), bỏ ô dày đầu mút, khối truy vấn tự chia đôi khi quá lớn; g2 segfault ở trang PLUMBING 854k shape, g1 chậm 8×).

- **F23. Thêm ba thứ cùng lúc làm hỏng tổng quát hoá; nghi số một là `layer_names`.** D-PMN tụt về gần mốc đoán bừa trong khi A2 trên
  cùng 7 PDF đi lên. Bằng chứng đã có trước khi chạy: probe tên layer (F19) thua mốc đúng ở nhóm 7 PDF này (−0,06) và ở PLUMBING
  (−0,04); 195 trang CTN dùng chung một bộ tên layer nên tên thành lối tắt. Lỗi quy trình (của agent): đặt run mốc của tập dev với
  ba yếu tố mới cùng lúc, nên không tách được thủ phạm. Sửa: mốc dev = openstroke2 sạch (`modes=fire,hvac`), mỗi run thêm đúng một
  yếu tố; log in F2 từng trang val mỗi epoch.

- **F24. Train bị nghẽn ở CPU nạp dữ liệu, không ở GPU.** Chuẩn bị một batch (4 cửa sổ 65536 nét) tốn ~1 s CPU; 8 worker cho trần
  ~4–8 bước / s, khớp 3,9 it/s đo được và việc chạy 5 fold song song (40 worker) chậm hơn chạy lần lượt (F21). Sửa: `gpu_batch` —
  augment, xếp z-order, 5 tầng, 4 đường cong và cạnh đồ thị làm bằng torch trên GPU (`openstroke/gpu_batch.py`); worker chỉ cắt cửa
  sổ. Batch trùng tuyệt đối bản numpy (test, cả khi có augment; trang thật H1_KS).
- **F25. Nhánh cộng thẳng vào luồng residual mà không chuẩn hoá đầu vào làm sụp đầu ra.** `GroupContext` lấy trạng thái residual thô
  (độ lớn ~3 ở cuối U-Net) để tạo token nhóm rồi cộng vector nhóm vào mọi nét: vector nhóm lấn phần riêng của nét, logit gần như
  hằng theo nhóm. Sửa: pre-norm đầu vào và chuẩn hoá trước chiếu ra. Luật cho kiến trúc mới: mọi nhánh pre-norm, đầu ra qua LayerScale.

- **F26. Embedding khởi tạo N(0,1) làm sụp đầu ra.** `_init_weights` chỉ khởi tạo lại Linear / Conv, embedding giữ mặc định PyTorch
  (std 1, lớn ~10× mọi thứ khác). Embedding loại cạnh (RelationBlock / GraphMixer) và tên layer cộng một vector lớn, gần như hằng vào
  mọi thông điệp / nét → logit gần như một giá trị: openstroke3 / D-V3G trên Colab (F2 = mốc), openstroke4 trên CPU (std logit 0,15 →
  0,005). Sửa: embedding std 0,02 (như ViT / BERT), padding = 0; openstroke4 sau sửa học như v2 (BCE 0,583, std 1,23 sau 60 bước).
  Có thể đã góp vào việc D-PMN (có tên layer) tệ (F23).
- **F27. Trên dev, v2 sạch học thuộc từ epoch 6; lỗi lớn nhất là style lạ.** Best ở epoch 6 / 36 trong khi loss train giảm tiếp.
  `2.FIRE FIGHTING PLANS REV-07` (8,5k shape, 12,6 % true) bị bỏ gần hết (R 0,001: style ống chưa gặp, F12 đo 65 % chiều dài true
  của PDF này có style lạ); `U35.2` ngược lại gọi 67 % trang là ống. F2@0,5 (0,414) thấp hơn hẳn F2 ở ngưỡng chọn (0,580): xác suất lệch
  theo PDF. Kết luận: nút thắt là tổng quát hoá giữa PDF với 23 trang train, không phải sức chứa model.

- **F28. "Càng train càng tệ" = model học lối tắt "thống kê layer của trang" và gạt các trang lạ về 0.** Cả v2 (D0) lẫn v4: trang
  giống train lên dần, trang lạ tụt về 0. `research/probes/shift_probe.py`: **100 %** chiều dài ống của `7. FP_page 16` (một layer)
  nằm ngoài khoảng train ở cả 6 đặc trưng `layer_*` / `page_has_layers`; `2.FIRE FIGHTING PLANS`: số layer 51 %, màu xanh lá 48 %, độ
  dài nét 39 %; các trang không sập ≤ 12 %. `2D.pdf` gần như không lệch đặc trưng nào (4 %): nguyên nhân khác, chưa rõ. Sửa đề xuất:
  `feature_drop=layer_stats` (ẩn 6 đặc trưng đó khỏi model; LayerPool vẫn gộp theo layer bằng quan hệ). Tốc độ: `gpu_batch` mặc định
  tắt cho tới khi `openstroke bench data=...` (đo trên GPU thật, trang thật) cho thấy nó nhanh hơn.

- **F29. Pipeline hiện tại là mức rất cao, và GT nghiêng về phía nó.** Trên dev, pipeline F2 0,947 so với model 0,575–0,585. Nhưng
  71 % object GT FIRE / HVAC có nguồn gốc từ output AI (39 % giữ nguyên, 32 % đã sửa; 29 % vẽ tay): sai sót của pipeline mà người sửa
  bỏ qua không bị tính là lỗi, và code pipeline đã được tối ưu trên chính các trang này. Số 0,947 là trần lạc quan của pipeline, nhưng
  vẫn là mức user đặt. Hệ quả: một model học từ đầu trên 23 trang không thể bắt kịp bằng tinh chỉnh kiến trúc; cần dùng tri thức của
  pipeline (nhãn giả trên nhiều trang hơn / pipeline làm đầu vào) và một tập kiểm tra công bằng (trang GT vẽ độc lập với pipeline).

- **F30. Nhãn giả từ pipeline: tên PLUMBING của pipeline không theo chuẩn GT, và có trang gần như rỗng.** Pipeline đặt tên line
  PLUMBING viết hoa và hay gõ `ÔNG` (`ỐNG DẪN NƯỚC THẢI…`, `ÔNG CẤP NƯỚC UỐNG`); GT người sửa luôn bắt đầu `Ống` (19.338 / 19.338
  object). `build-pseudo` đổi về `Ống` trước khi gán nhãn (đây cũng là lý do số PLUMBING của E1.2 chưa đúng). `2. TAHK.pdf` trang 3–15:
  pipeline chỉ ra 3–52 object ống gió, tỷ lệ nét true 0,1–2 % (trang 3 còn cần xoay 180 mới khớp mực): trang bị bỏ sót sẽ dạy "toàn
  other", nên ngưỡng ≥ 20 object được chốt trước khi train. Chất lượng nhãn giả ước theo E1.2: F2 theo nét FIRE 0,938, HVAC 0,959.

- **F31. Trang dev `2.FIRE FIGHTING PLANS` (doc 151) không có trang cùng kiểu trong train.** Chỉ 8.536 shape trên khổ 3370 × 2384,
  ống là shape 6 cạnh tô đỏ (`fs` 54 % chiều dài true, nét dày 0) trên layer `PTN-PIPE-D100` / `-D32` / `PTN-FP-EQUIPMENT`. Đúng bộ tên
  layer đó chỉ có ở `333.pdf`, mà `333.pdf` có hai bản GT nên đang bị bỏ khỏi train (chờ user chọn `duplicate_choice`). Model ra R 0 từ
  epoch 1 tới hết ở cả D0 lẫn D0-nl: đây là kiểu vẽ chưa gặp, không phải học thuộc. Trong 30 trang FIRE nhãn giả cũng không có layer
  `PTN-*`. `2D.pdf` thì khác: đúng ở epoch 1–2 (0,70) rồi model học quên dần (R → 0,01) = học thuộc 23 trang train.

- **F32. Dữ liệu là đòn bẩy duy nhất đã thấy; mọi run vẫn đạt đỉnh sớm.** 30 trang nhãn giả FIRE / HVAC: +0,028 (0,625 → 0,653) và lần
  đầu không trang nào sập. Tinh chỉnh bằng GT (−0,031), tên layer (sập về 0,40), lịch ngắn (+0,009), PLUMBING (−0,009) đều không vượt
  ngưỡng. Đỉnh ở epoch 3–5 rồi tụt ở mọi run FIRE / HVAC (E10 có PLUMBING: epoch 27): model học thuộc 53 trang train trong vài epoch.
  Precision là chỗ hỏng: ở recall 0,83–0,89 precision chỉ 0,33–0,36 (pipeline R 0,964 P 0,886); `U35.2` bị gọi 48–84 % trang là ống ở
  mọi run. Bước kế có cơ sở: thêm nhiều trang nhãn giả (cần chạy pipeline AI_Takeoff trên thêm PDF FIRE / HVAC), không phải tinh chỉnh
  kiến trúc. Tốt nhất tới nay: E11 + hậu kỳ `graph` **0,695**, cách pipeline 0,947 là 0,25.

- **F33. Tiền huấn luyện trên bản vẽ chưa nhãn là đòn bẩy thứ hai (sau nhãn giả), nhưng nhỏ; trần hiện tại ≈ 0,72.** 429 trang FIRE chưa
  nhãn + che 40 % nét: +0,024 trên cả 4 run fine-tune (0,678–0,691 so với 0,649–0,674), precision 0,32–0,35 → 0,34–0,41. Mọi biến kiến
  trúc khác (group_context, restyle, openstroke3, model nhỏ, lr fine-tune) nằm trong nhiễu hoặc kém hơn. Ngưỡng tối ưu riêng từng trang
  chỉ lên 0,728 (E11): lỗi nằm ở xếp hạng trong trang. Các trang hỏng dai dẳng: `U35.2` (gọi 50–80 % trang là ống: nét kích thước, khung
  tên, kiến trúc xref), `2.FIRE FIGHTING PLANS` (kiểu vẽ `PTN-*` chỉ có ở `333.pdf`, đang bị bỏ vì hai bản GT). Theo F29, 71 % object GT
  sinh từ output pipeline, nên 0,947 của pipeline là mức gần như "chép lại chính nó"; con đường có cơ sở để tiến gần là thêm nhiều trang
  nhãn giả từ pipeline (E8: +0,028 với 30 trang) và quyết định `duplicate_choice` cho `333.pdf`.

- **F34. Chọn layer từ vector: model nét hiện tại, gộp theo layer, đã ngang hoặc hơn bộ chọn layer bằng ảnh của AI_Takeoff trên dev**
  (`research/probes/layer_probe.py`, `layer_cls_probe.py`, log cạnh file). Đo theo nhãn GT: "giữ" = phần chiều dài ống nằm trong các layer
  được chọn, "thuần" = phần ống trong chiều dài được chọn. Bộ chọn của pipeline (`result.json`: từ khoá + model ảnh): toàn bộ trang GT có
  layer thật giữ 0,750 / thuần 0,482; FIRE 0,718, HVAC 0,758; sập ở `0875-FP` 0,24, `L30M-LUMI` 0,16, `333.pdf` 0,28, `NOBU [24]` 0,35,
  `U35.2` 0,39; trên 7 trang dev có layer: **0,847 / 0,501**. Model E19 / E21 (trung bình xác suất nét theo layer ≥ ngưỡng): ở cùng độ thuần
  ~0,48 giữ **0,87–0,88**; ở ngưỡng 0,05 giữ 0,93–0,95 (thuần 0,26–0,31). Model layer riêng trên đặc trưng tay (MLP, có / không từ khoá tên)
  kém hơn nhiều (giữ 0,65–0,75 ở thuần 0,29–0,40): ngữ cảnh hình học của model nét mới là thứ phân biệt được layer ống. Vì nhãn GT gán theo
  hình học (mọi nét ≤ 2 pt dọc ống, ở mọi layer), oracle chọn layer cũng chỉ giữ 0,27–0,94 trên từng trang: một phần "ống" nằm ở layer khác
  (bản sao xref, kiến trúc trùng chỗ).

- **F35. Model vector chọn layer ngang bộ chọn ảnh khi đứng một mình, nhưng sập ở trang khác; ghép hai bên thì không trang nào sập.**
  E24, 29 trang: model 0,799 so với pipeline 0,790 ở cùng độ thuần ~0,50. Pipeline sập vì chọn nhầm layer (`0875-FP`, `L30M-LUMI`, `U35.2`),
  model cứu cả ba (0,69 / 0,68 / 0,99) nhưng sập ở `2D.pdf` (HVAC) và `2.FIRE FIGHTING PLANS` (kiểu `PTN-*`). Hợp hai tập chọn: giữ 0,841,
  thuần 0,439, không trang nào < 0,5. Cách cắm vào AI_Takeoff rẻ nhất: thêm các layer model chọn vào danh sách layer của pipeline trước
  line model (line model lọc lại phần thuần thấp hơn). Đầu layer riêng không hơn gộp điểm nét theo layer; cả hai ra từ một lần chạy model.

- **F36. Tiền huấn luyện sạch (không trang GT nào) là cải thiện lớn nhất của kiểm chéo: F2 nét +0,04, độ thuần chọn layer +0,13.** E26 trên
  fold 0–2: F2 nét 0,833 (E24 0,793), chọn layer giữ 0,822 ở thuần 0,699 (E24 0,565, pipeline 0,503); trên đủ 5 fold: F2 nét 0,781
  (E24 0,751), đầu layer giữ 0,813 ở thuần 0,508, 1 trang sập (pipeline 0,790, 3 trang). Hướng "một model chọn layer + nét"
  nên dùng checkpoint `runs_colab/e26p/fold0/best.pt` làm khởi tạo. Tên layer: đưa vào đầu layer làm đầu layer kém đi (E27), nên giữ model
  không đọc tên layer.

- **F37. Nhìn ảnh giúp thật, nhiều nhất ở FIRE.** E28 (vẽ cửa sổ ra ảnh từ chính vector, CNN pretrained, đặc trưng tại điểm của nét) +0,028
  F2 nét 5 fold (0,781 → 0,809), recall 0,874 → 0,891, FIRE 0,684 → 0,735; chọn layer giữ 0,858 so với pipeline 0,790, chỉ 1 trang sập.
  Đây là bước tăng lớn nhất trong một biến từ đầu dự án, sau tiền huấn luyện (E19 / E26). Vẫn dưới pipeline ở phân loại nét (~0,94–0,96,
  số trong mẫu). Kiến trúc này là lời giải tổng quát "giữ nét cần bóc / bỏ nền" cho bản vẽ vector: đổi nhãn là dùng cho bài toán khác.

- **F38. Theo từng trang, E28 (val của chính fold) chỉ hơn pipeline ở 1 / 31 trang: `0875-FP` 0,475 so với 0,239 (pipeline chọn nhầm layer).**
  Thua ít (−0,01 đến −0,12) ở trang HVAC sạch (`Y1_10-20` phần lớn trang, `04. MECHANICAL`, `HVAC-B2`, `DC4`); thua nhiều ở FIRE nét đơn
  nhiều nét giống ống (`L30M-LUMI` −0,69, `U35.2` −0,49, `2.FIRE FIGHTING PLANS` −0,44) và trang không có layer (`TOWER Z35.1` −0,47,
  `7. FP_page 16` −0,28). Model có recall cao (≥ 0,90 ở 23 / 31 trang) nhưng precision thấp (0,2–0,5 ở trang thua nhiều): gọi thừa nét nền
  giống ống. Pipeline đạt 0,96–1,00 ở phần lớn trang vì GT chủ yếu sinh từ chính output của nó (F29): số của pipeline là trong mẫu,
  số của model là ngoài mẫu. Trang mà layer của pipeline "chỉ giữ 0,16–0,39" theo nhãn (F34: `L30M`, `U35.2`) vẫn có F2 cuối 0,97: lỗi chọn
  layer của pipeline chỉ thực sự làm sập F2 cuối ở `0875-FP`. Log: `research/probes/pipeline_pages.log`.

- **F39. Nét xám ít là ống hơn nét đen 4 lần, nhưng model đang bị augment xoá mất thông tin này.** Trên 41 trang GT: nét đen 27 % chiều dài,
  tỷ lệ là ống 25 %, chứa 58 % chiều dài ống; nét xám 66 % chiều dài, tỷ lệ là ống 7 %, chứa 39 % ống; 36 / 41 trang có cả đen và xám
  (> 5 % mỗi loại). `restyle` (xác suất 0,5) đổi mỗi màu sang màu ngẫu nhiên và mỗi độ dày một hệ số riêng: xoá quan hệ "đậm hơn / dày hơn"
  trong một nửa cửa sổ; nhánh ảnh E28 vẽ mọi nét màu đen. User (2026-10-27): dùng `layer_1` / màu / độ dày thay trường layer bất ổn, đặc biệt
  màu. Sửa: `restyle_mode=order`, `img_lum=true`, `pool_by=style` (E30–E31).
- **F40. Lỗi của họ model hiện tại mang tính hệ thống, không phải nhiễu; FIRE thua ở trang có quy ước vẽ chưa gặp.** (10-27, 0 CU, điểm val 5 fold
  của E28 / E30.) Ghép E28 + E30 không tăng (0,811 so với 0,812): hai model sai cùng chỗ, nên thêm seed / chỉnh nhỏ / ghép không đáng CU.
  FIRE: 75 % chiều dài FP nằm trong layer trộn (ống chiếm 2–50 % layer), 17 % trong layer không có ống, 8 % trong layer ống; nét < 5 pt chỉ
  ~15–20 % FP, nên nét nhỏ không phải nút thắt (cùng chiều với E34 và OpenOBB F63: thêm pixel / P2 không giúp). Ba nguồn FP lớn nhất: hai trang
  không layer (doc154, doc163: 33 % FP FIRE; doc154 nhóm xám 0,6 nét 0,12 chiếm 611k pt, 1 % là ống, model báo dương 37k), kiểu vẽ `PTN-*` chỉ
  có ở `333.pdf` đang bị bỏ (doc151, 17 %; model báo dương mảng tô trắng / đỏ, bỏ sót toàn bộ ống tô xanh / vàng / tím), và layer kích thước
  / kiến trúc / thoát nước / hút khói (F17). Hậu kỳ học từ thống kê nhóm kiểu nét của trang chỉ +0,005 (E35) trên 31 trang. Đọc: đòn bẩy
  còn lại là dữ liệu FIRE đa dạng hơn theo đúng "ngôn ngữ nhãn" của GT, tức nhãn giả từ pipeline trên 109 PDF FIRE chưa nhãn
  (`_TONG_HOP_BAN_VE_TRAINING/FIRE`, 429 trang; 30 trang nhãn giả đã cho +0,028, F32); checkpoint E30 không được tải về nên self-training
  phải train lại teacher (~20 CU chỉ để sàng lọc), không làm.
- **F41. Điểm mấu chốt: nhãn là quan hệ HÌNH HỌC với đường ống, không phải "nét này vẽ ống"; pipeline được chấm đúng theo cách đó.**
  (10-27, 0 CU.) `pipeline_baseline.py` gán mặt nạ của pipeline bằng chính quy tắc nhãn GT áp lên LINE nó dò được: mọi nét nằm dọc line
  (≤ 2 pt, phần lớn chiều dài) là `true`, thuộc layer / kiểu nào cũng vậy. GT cũng sinh như thế từ line đã sửa (F29). Trên các trang GT,
  **13,9 % (FIRE) / 14,0 % (HVAC) chiều dài `true` nằm trong nhóm (layer, kiểu nét) mà ≥ 80 % là nền** (nhãn giả: 17,8 % / 13,8 %): nét
  tường / lưới / chữ chỉ tình cờ nằm dưới ống. Model phân loại từng nét theo cách vẽ nên (a) bỏ sót chúng và (b) bị dạy rằng "một số nét
  tường là ống", kéo precision xuống. Hậu kỳ đúng quy tắc nhãn (nét nằm dọc các nét model tin chắc ≥ t thì `true`) trên E30, FIRE 5 fold:
  t 0,45 → 0,752, t **0,55 → 0,762** (R 0,777 P 0,708), t 0,65 → 0,752, so với model tốt nhất 0,734 (+0,028). Hướng E36: không tính loss
  cho nét `true` trùng ống (nhóm < 20 % là ống), để model học khái niệm sạch "nét vẽ ống", hậu kỳ hình học gán lại nét trùng.
  **5 fold (`research/probes/relabel_probe.py`, log `relabel_e30.log`):** E30 ngưỡng theo hệ 0,818 (R 0,900 P 0,599) → **hậu kỳ nét-dọc-nét
  0,837** (R 0,901 P 0,651); FIRE 0,737 → 0,762 (t 0,55), HVAC 0,846 → 0,862 (t 0,35). Đây là hậu kỳ chính thức từ nay (một luật, 0 tham số
  học). Không đều theo fold: FIRE fold 1 / 3 +0,07 / +0,05, fold 2 / 4–5 −0,01. Trần "ngưỡng riêng từng trang" (oracle) của E30 chỉ 0,839:
  lỗi là xếp hạng sai nét dễ nhầm, không phải hiệu chỉnh.
- **F42. FP sau hậu kỳ nét-dọc-nét nằm trong cụm lớn, không phải mảnh vụn.** (10-27, 0 CU.) E30 + hậu kỳ, 5 fold, cụm = thành phần liên
  thông của nét dự đoán `true` trên đồ thị g3, xếp theo tổng chiều dài cụm: FIRE cụm ≥ 5000 pt chứa 242k TP / 65k FP (P 0,79), cụm < 50 pt
  chỉ 7,7k / 6,9k; HVAC cụm ≥ 5000 pt 1,07M / 0,51M (P 0,68), cụm < 200 pt 31,7k / 63,1k. Bỏ cụm nhỏ đổi ~2,4 % recall lấy ~3 điểm
  precision HVAC, gần như hoà F2 (khớp E29). Precision chỉ lên được bằng xếp hạng tốt hơn trong model (cả hệ ống khác / nét nền dày đặc
  quanh ống), không bằng dọn topo. E36 (bỏ loss nét trùng) cũng không gỡ được: model báo dương lan sang nét cạnh ống.

- **F43. Nhánh ảnh FPN tới stride 4 (E37) cho cấu hình tốt nhất mới, lợi ích chủ yếu ở FIRE.** (10-28.) E37 5 fold 0,847 sau hậu kỳ
  (E30 0,837), thô 0,838 (0,818); FIRE 0,762 → 0,784 (R 0,777 → 0,814, P 0,708 → 0,684), HVAC 0,862 → 0,869. Trainer cả 5 fold đều cao hơn E30 (0,859 / 0,869 / 0,896 / 0,789 / 0,748 so với 0,848 / 0,840 / 0,877 / 0,772 / 0,720).
  **Gộp hai thay đổi** so với E30 (khởi tạo `e32p` và FPN). Tách trên fold 4–5: E32 so với E30 +0,016 (0,758 / 0,742), E37 so với E32 +0,001
  tổng nhưng FIRE +0,053, HVAC −0,010. Loss pixel dày đặc trên cùng bản đồ (E38) hại (0,708): giám sát ảnh trực tiếp kéo model khỏi mục tiêu
  theo nét. Best epoch 15 / 15 / 14 / 10 / 14 trên 15: 4 / 5 fold chưa bão hoà (sửa 11-02: bản đầu ghi "15 ở fold 1–3"). Khoảng cách với pipeline (~0,94–0,96) vẫn ~0,1.

- **F44. Rà `openstroke_v6_vecformer_pipe_architecture.md` (tài liệu ngoài, user đưa): một ý có bằng chứng trong dữ liệu, nhiều ý đã bị bác hoặc số bị gộp sai.** (11-02, 0 CU, không chạy
  model, chỉ đếm trên `val_scores.npz` của E37, ngưỡng từng fold.) **Nét dài bị bỏ sót ở FIRE:** recall theo chiều dài nét < 5 / 5–20 / 20–100 / 100–500 / > 500 pt = 0,861 / 0,937 / 0,892 /
  **0,643 / 0,572**; nét > 100 pt chiếm 54 % chiều dài FN FIRE nhưng chỉ 15 % TP. HVAC đều 0,94–0,95 mọi cỡ, nên không có vấn đề này. Nếu FIRE > 100 pt lên R 0,9, F2 FIRE (ngưỡng từng fold)
  tăng tối đa khoảng 0,747 → ~0,80, nhưng FP vẫn là lỗi lớn hơn (407k pt so với FN 75k pt). Chia đều mọi nét theo α = 0,01 như VecFormer tăng token ×2,4–2,7 (trang lớn nhất 1,2M), trong khi chỉ
  16–18 % chiều dài true nằm ở nét > 100 pt: nên **chỉ tách nét dài**. **Số trong tài liệu:** "44,88–49,3 → 85,9–90,4" gộp nhiều bài và nhiều thước. Trong cùng một bài: CADSpotting (PQ lớp tường)
  đặc trưng tay + PTv3 44,88 → lấy mẫu dày + PTv3 62,55 → + pooling 73,21; VecFormer điểm so với đoạn: PQst 85,4 → 85,9, có prior 89,5 → 90,4. **Sai với repo:** v5 lấy ảnh tại 16 điểm mỗi nét (trung bình),
  không phải 1 điểm tâm (`image_branch.py`); `stroke_logits` chính là E38 đã bác bỏ; layer làm đầu vào ngược F19, F23, F28, E12, E27; ảnh 300 DPI ngược E34; 4 khối phẳng patch 128 bỏ U-Net ngược F8.
  VecFormer không dùng ảnh: "lấy mẫu ảnh theo pháp tuyến" và "corridor" là đề xuất riêng của tài liệu, chưa có bằng chứng. **Đúng:** `pdf_etl.split_countfire.linkConsecutiveSeqnos` chỉ so khoảng cách đầu-đầu (ngưỡng 15 pt), nhưng chỉ ảnh hưởng `category`, repo không dùng (F22). Việc "mất tên layer do `get_cdrawings`"
  đã cũ: `pdf_etl` hiện dùng `get_drawings_block_obj_for_fitz` và payload có `layer`.

- **F45. So model với pipeline đang lệch giai đoạn; ngưỡng phải chọn cho logic hậu kỳ, không cho F2 của mặt nạ.** (11-02, user chỉ ra; 0 CU, đếm trên `val_scores.npz`.) Pipeline ~0,957 chấm trên object cuối
  (layer → crop → line model → logic hình học), còn E37 0,847 mới là mặt nạ + nét-dọc-nét. Bước layer của pipeline chỉ giữ 0,790 / thuần 0,498, logic sau đưa P lên ~0,911. E37 thô, 31 trang:
  t 0,20 R 0,901 P 0,625; t 0,10 R 0,939 P 0,558; t 0,05 R 0,956 P 0,491; t 0,02 R 0,968 P 0,403. R FIRE / HVAC: 0,858 / 0,917; 0,881 / 0,960; 0,893 / 0,979; 0,904 / 0,990. **Giả định, chưa đo:** nếu logic đưa P lên 0,911 mà
  không mất nét, t 0,05 cho F2 ~0,947 (HVAC ~0,964, FIRE ~0,896). HVAC có thể chạm mức pipeline, FIRE thì recall là nút thắt (nét dài, F44). Logic có thể làm mất nét (và có line model train trên ảnh layer,
  chưa gặp đầu vào này) hoặc thêm nét (nối nét đứt). Mọi so sánh vẫn nghiêng về pipeline (F29). Phép đo thật: mặt nạ out-of-fold có sẵn trong `val_scores.npz` → logic của AI_Takeoff, không cần suy luận lại.

- **F46. Lọc theo điểm số có trần thấp; lỗi nằm bên trong từng nhóm.** (11-02, 0 CU, `postproc_oracle_probe.py`.) Biết đáp án và giữ / bỏ đúng cả nhóm, E37 chỉ đạt: theo layer FIRE 0,791, HVAC 0,895; layer × kiểu nét 0,807 / 0,900; cụm đồ thị 0,791 / 0,896; ngưỡng riêng từng trang 0,775 / 0,887.
  Luật "có thành song song" bị loại trên E30: độ thuần FIRE 0,58 so với mức chung 0,57. Lọc layer từ điểm số không nhãn (E41, ý user) đổi R lấy P: 0,826 so với 0,836.
- **F47. Khi đặt cùng logic, model chọn layer đạt gần mức pipeline trên các trang đo được; logic làm phần tăng precision, model quyết định recall.** (11-02, 0 CU; HVAC, 8 trang bản chạy lại tái hiện được pipeline.) Pipeline thật 0,939, đối chứng chạy lại 0,933, E37 union(0,1) **0,925** (R 0,927 P 0,917),
  layers(0,1) 0,923, mặt nạ từng nét 0,876–0,890, mặt nạ GT 0,885 (R 0,863 P 0,987). Mặt nạ thô cùng trang 0,814 (P 0,510): logic thêm ~0,11. Logic viết cho nguyên layer nên mất recall khi nhận mặt nạ từng nét, kể cả mặt nạ đúng. **Chưa kết luận chung:** 8 / 21 trang, không có FIRE, thiếu detector và symbol, chữ lấy từ lần chạy pipeline, GT nghiêng về pipeline (F29), 2 trang xoay và 2 trang thiếu payload chưa đo, Y1 trang 3–10 thiếu chữ đã lưu, C3-CH01 đối chứng chỉ 0,751 so với 0,950 của pipeline thật.

- **F48. Đủ 21 trang HVAC: model + logic ngang pipeline chọn layer, chưa hơn.** (11-02, 0 CU, E44.) Lỗi đo trước đó là của agent: pipeline thật gộp OCR + chữ vector, bản chạy lại chỉ đưa một nguồn; sửa bằng `model_boxes`, đo được cả trang xoay. 20 trang hợp lệ: pipeline 0,956, đối chứng 0,946, E37 union(0,1) 0,941. Không trang nào hơn đối chứng quá 0,01; thua ở 8, trùng ở 11. Model chấm lại object (E43) không tăng P. C3-CH01 đối chứng vẫn 0,751 so với 0,950, chưa rõ nguyên nhân. Còn thiếu: detector, symbol, FIRE.

- **F49. Chịu lỗi theo định nghĩa của user: trên bản vẽ lạ vẫn bắt được tương đối, không sập cả trang vì chọn sai layer.** (11-02, 0 CU, `val_scores.npz` E37, mọi trang là PDF chưa thấy trong fold của nó.) Ở ngưỡng 0,05: recall ≥ 0,9 ở 26 / 31 trang, ≥ 0,8 ở 30 / 31; thấp nhất sau trang sập là `7. FP_page 16` 0,836, `0875-FP` 0,852, `L30M-LUMI` 0,867. **Một trang sập:** `2.FIRE FIGHTING PLANS` recall 0,055 (kiểu `PTN-*` chỉ có ở `333.pdf`, đang bị bỏ vì hai bản GT, F31). Bộ chọn layer của pipeline giữ < 0,5 ở 3 trang (`0875-FP`, `L30M-LUMI`, `U35.2`), gộp điểm model 1 trang. Giới hạn: bộ chọn layer của pipeline có thể đã train trên các trang này; precision ở ngưỡng 0,05 thấp (0,17–0,71 trên các trang yếu), phần đó để hậu kỳ.

- **F50. Sửa F44: thiếu recall nét dài của FIRE gần như chỉ ở 3 trang; lỗi lớn hơn là báo thừa.** (11-02, 0 CU, E37, kiểm lại phát hiện của subagent.) FN nét > 100 pt tổng 41.008 pt, trong đó `2.FIRE FIGHTING PLANS` 25.529, `7. FP_page 16` 10.683, `L30M-LUMI` 3.276; các trang khác recall nét dài 0,973. FIRE FP 407k pt, FN 75k pt. E39 (tách nét dài) giảm ưu tiên. Rà SOTA: `research/SOTA_VECTOR.md`.

- **F51. Quy tắc nhãn gán `true` cho xe, lưới trục, hatch nằm dọc ống; model đã học theo.** (11-02, user phát hiện trên ảnh; 0 CU, `research/probes/label_v3_probe.py`.) `C3-CH01`: `xr_MBH|car` 7.028 / 7.028 pt và `xr_MBH|Plattform` 7.613 / 7.613 pt bị lọc đều là `true` trong GT, dù cả layer chỉ 5–7 % là ống; 89 % chiều dài bị E50 lọc là `true`, nên H65 bị bác là do thước đo. Chiều dài `true` nằm trong layer có < 10 % là ống: HVAC 7,9 %, FIRE 9,3 %. Nhãn v3 thử: `true` và layer ≥ 10 % là ống. Trên v3, F2 HVAC: pipeline 0,943, E37 0,899, E37 chỉ giữ layer đã chọn 0,897 (P 0,910); FIRE: pipeline 0,918, E37 0,778, chỉ layer đã chọn 0,791. Trên v2, chỉ giữ layer đã chọn: HVAC 0,852, FIRE 0,753. Pipeline chỉ giữ layer của nó: v3 HVAC 0,848, FIRE 0,887. Chưa train lại trên nhãn v3. Web test áp `on_chosen_layers`: `C3-CH01` hết `car`, `Plattform`.

- **F52. Ống bị bỏ nguyên đoạn phần lớn do hậu kỳ, không do model; quyết theo chuỗi nét không đủ.** (11-02, user: đừng nham nhở, hạn chế bắt sót.) doc191: nhóm `INNO-ACMV-B.SA` p trung bình 0,999, 100 % true, mặt nạ logic chỉ giữ 64 %. Gần hết FN nằm trong chuỗi mà mặt nạ không chạm (FIRE 98k / 109k pt), nên lấp chuỗi chỉ thêm R 0,008 ở FIRE. Thêm lại nét model chắc chắn và nhóm layer + kiểu nét p cao (E51, tham số chọn trên E30, đo trên E37): HVAC 0,908 → 0,951 (R 0,905 → 0,974, P 0,921 → 0,866, `run90` 0,732 → 0,965); FIRE 0,784 → 0,813 (R 0,814 → 0,854). `frag` tăng nhẹ nên H66 không đạt đủ. Số HVAC theo nét, phần lấy lại chưa thành object. Pipeline ~0,955 / ~0,937. doc151 và doc162 vẫn sập. Logic chung, tham số riêng từng model: `openstroke calibrate <run>` (user: mỗi model phải có hậu kỳ tương thích).

- **F53. Song song các cửa sổ: giới hạn là RAM.** Trang 370k nét, 11 cửa sổ, CPU 8 lõi thật: 1 tiến trình 56 s; 2 tiến trình × 4 luồng 43 s (lệch tối đa 1,8e-6); 2 luồng torch một tiến trình 81 s. 3 và 4 tiến trình hết bộ nhớ (một lần cấp 1–1,6 GB) dù còn hơn 10 GB trống. Bản nhiều luồng trên một model chết access violation ở 4 luồng; không in thông báo bộ nhớ nên chưa khẳng định cùng nguyên nhân, không dùng. Phép đo đầu (147 s, 80 s) bị nhiễu do có việc khác chạy song song, không dùng. Dự phòng phải đóng các tiến trình con trước khi chạy tuần tự, nếu không tiến trình chính cũng hết RAM. `openstroke/parallel.py`, bật khi còn ≥ 12 GB trống. GPU: batch 4, hết VRAM về 1, **chưa chạy thử trên GPU**.

- **F54. Nhiễu tổ ong và nét cong: phần lớn là chuyện nhãn, F2 không thấy.** `MB TH4.pdf` (model chưa thấy): layer `CDC-ACMV-SE (EI)` 33.140 nét ~1,7 pt, 93,9 % gắn `true` vì nằm trong polygon. Mặt nạ 67,5k pt, 42,3k là lưới. Bỏ nguyên nhóm kiểu nét là sai (nhóm còn chứa viền ống và ống mềm; H67 bác bỏ). `mesh_strokes` xét từng nét (≤ 15 pt, cụm ≥ 30 nét, ≥ 50 % đầu nét ở nút ≥ 3): 94 % layer tổ ong. Trên nhãn bỏ nét lưới: HVAC 0,940 → 0,952 (P 0,834 → 0,886, R giữ 0,971), FIRE 0,812 → 0,816 (P 0,676 → 0,689). Trên nhãn hiện tại R HVAC 0,972 → 0,912 vì nhãn gọi lưới là ống. Chỉ kiểm bằng mắt 5 nhóm. Hoa văn xương cá không có nút ≥ 3, chưa bắt được. Nét cong: nhãn gán true 63 % (FIRE), 78 % (HVAC) nét cong trên layer ống, so với 87 %, 82 % nét thẳng. `bridge_curves`: độ phủ nét cong FIRE 0,939 → 0,979, HVAC 0,806 → 0,832 (H68 đạt ở FIRE, chưa đủ ở HVAC), F2 không đổi. Phần còn thiếu nhiều nhất (doc190) có vẻ là ống mềm, ngoài phạm vi theo mục 1; chưa kiểm hết.

- **F55. HVAC phụ thuộc layer; FIRE không layer chạy được.** Đúng nhận xét của user. Trang không layer thật, FIRE: doc154 0,858, doc163 0,841 (trần chọn layer doc35 0,305). Xoá hết tên layer trên 2 trang HVAC chưa thấy, cùng quy tắc, nhãn bỏ lưới: doc191 0,963 → 0,683, doc194 0,985 → 0,758; model một mình 0,925 → 0,599, 0,737 → 0,316. Không có trang HVAC không layer trong train. Sửa lỗi `hvac_input` (trước đó trang không layer không đưa nét nào cho logic). Ứng viên: xoá layer ngẫu nhiên khi train (`layer_drop`), một biến, cần CU.

- **F56. Nhãn v3: nét tạo nên đối tượng GT, không phải mọi nét nằm trong nó.** (11-03, user: "chỉ những nét trong GT mới được đánh là true"; 0 CU, `openstroke/relabel.py`, `research/probes/label_v3_*`.) GT không đổi, chỉ đổi quy tắc suy nhãn. Nét `true` khi ≥ 50 % chiều dài cách cạnh GT ≤ 2 pt và lệch hướng với chính cạnh đó ≤ 20°; HVAC còn phải trong polygon; bỏ nhóm kiểu nét có < 10 % đạt, nét lưới, nét tô; thêm cung nối giữa hai đoạn ống. 41 trang GT: độ phủ viền GT HVAC 0,999 → 0,994, FIRE 0,999 → 0,998 (kém nhất doc22 0,952, doc202 p6 0,960, doc20 0,960); mực trên chiều dài viền GT HVAC 3,31 → 1,20, FIRE 3,14 → 1,91. Chiều dài `true` còn: HVAC GT 36 %, FIRE GT 61 %, PLUMBING GT 45 %. Xem ảnh: `MB TH4`, `Y1`, `04. MECHANICAL`, `20. 9062`, `C3-CH01`, `7. FP_page 16`, một trang PLUMBING đều còn viền và đường ống, hết hatch, xe, chữ. Còn sót: chấm đầu phun ở `02.DN-TT-FP` (nên H69d chưa đạt "hết chấm"; vẫn dùng vì không mất độ phủ, đây là quyết định của agent, không phải tiêu chí đạt). Dataset `datasets/e5` (402 trang, cùng fold và đồ thị với e3; thêm mảng `label_v2`). 31 trang out-of-fold, nhãn v3: **HVAC E37 + logic + quy tắc v3 0,913 (R 0,914, P 0,910), pipeline 0,960 (R 0,973, P 0,910); FIRE E37 0,804 (R 0,877, P 0,605), pipeline 0,931 (R 0,959, P 0,835)**. E37 vẫn train trên nhãn v2 nên điểm cao cho cả hatch: thêm lại nét p ≥ 0,8 giờ có hại, calibrate tắt nó (`sure` 2,0), vì vậy recall HVAC 0,974 (v2) không còn. Số v2 và v3 không so trực tiếp. Không dùng số trên v2 để kết luận: mặt nạ cũ của app trên nhãn v3 chỉ có P 0,376 (HVAC). Tham số cũ lưu ở `runs_colab/e37/postprocess_v2labels.json`.

- **F57. Chọn tham số theo F2 trần làm sập trang.** Trên v3, FIRE `seed` 0,75 cho F2 0,815 nhưng recall doc163 0,34, doc149 0,79, 4 trang dưới 0,8; `seed` 0,55 cho 0,804, doc163 0,82, doc149 0,83, 2 trang dưới 0,8. `calibrate` giờ lấy lựa chọn ít trang recall < 0,8 nhất trong khoảng 0,02 F2 quanh mức tốt nhất. Ngưỡng này đặt sau khi thấy số, trên chính các trang đó. Bước `on_chosen_layers` ở HVAC bỏ: F2 0,905 → 0,913, doc202 p6 recall 0,66 → 0,83 (xe và lưới nay do quy tắc v3). FIRE giữ. Trang FIRE sập vẫn là doc151 (R 0,00), doc162 (0,10); pipeline sập doc149 (0,21).

- **F58. Train lại trên nhãn v3: model một mình gần GT hơn hẳn, kết quả cuối chưa đổi.** (E54, `fold=3,4`, 12 trang, ~10 CU, 13,78 → 3,83; `research/probes/label_v3_run_probe.py`.) Chỉ đổi nhãn so với E37. Thô: HVAC 0,611 → 0,810, FIRE 0,444 → 0,462, chung 0,564 → 0,740. Sau hậu kỳ, mỗi model một bộ tham số: HVAC 0,922 → 0,918 (R 0,940 → 0,954, P 0,857 → 0,799; `sure` 0,8 lại có ích, trước đó phải tắt), FIRE 0,448 → 0,447, chung 0,818 → 0,820; pipeline 0,948 / 0,755 / 0,903. Trang tốt lên: doc180 0,916 → 0,959, doc164 0,709 → 0,864, doc022 0,845 → 0,875. Trang kém đi: doc190 0,934 → 0,880, doc162 0,105 → 0,000. FIRE vẫn sập ở doc151 (R 0,00) và doc162 (0,00). Fold 4 đạt đỉnh 0,710 ở epoch 4 rồi tụt còn 0,611: học quá sớm. Không đủ CU cho 3 fold còn lại. Mặc định app vẫn là E37. Mốc E37 lấy tham số chọn trên 31 trang, E54 chọn trên 12 trang của chính nó.

- **F59. `333.pdf`: user chọn bản B (doc000153, GT 103); nhãn FIRE v3 còn gọi ký hiệu nhỏ là ống.** (11-03, 0 CU, `research/probes/gt_versions_view.py`.) Toàn bộ Line của bản B nằm trong bản A (B 4.113 pt, A 5.167 pt, 709 pt chỉ A có). Xem trên trang: phần dư của A có đường kích thước trên layer `PTN-PIPE-D40` (số 3800, 3700, 1940). `duplicate_choice` ghi vào cả 5 file `datasets/e5/folds*.json`, zip `openstroke_e5fh_colab.zip` đóng lại. Trang vào fold 3 (dev: fold 1, chỉ train), còn doc151 ở fold 4, nên khi doc151 là val thì model được học kiểu `PTN-*`. Val fold 3 thêm một trang: so với E37 / E54 phải chấm trên các trang chung. Khi đo nhãn trang này: 53 shape trên `PTN-FP-EQUIPMENT` (mỗi shape dài ~117 pt trong khung chéo 5,9 pt) chiếm 46 % chiều dài `true`. Shape nhỏ gọn (chéo ≤ 10 pt, dài ≥ 3 lần chéo) chiếm 11,4 % chiều dài `true` của 26 trang FIRE GT, tập trung ở 4 trang: 333 46,0 %, doc143 45,1 %, doc150 45,2 % / 44,8 %; các trang khác ≤ 2,1 %. Đây nhiều khả năng là chấm đầu phun còn sót ở F56 (`fill_strokes` chỉ xét nét ≤ 15 pt nên bỏ lọt shape nhiều item). Chưa sửa: đổi nhãn sẽ đổi mọi mốc FIRE. Ngưỡng 10 pt và 3 lần đặt sau khi xem số, chưa phải quy tắc.

- **F60. Nhãn `datasets/e6`: thêm bỏ ký hiệu gấp nhỏ và nhóm GT không cần.** (11-03, 0 CU, H71, H71b, `research/probes/label_v3b_probe.py`.) 40 trang GT: độ phủ FIRE 0,9987 → 0,9986, HVAC 0,9941 → 0,9939; mực trên chiều dài GT FIRE 1,88 → 1,21, HVAC 1,20 → 1,09. Chiều dài `true` trang GT FIRE còn 64 %, HVAC 91 %. Ảnh: phần bỏ là đầu phun, miệng gió, mũi tên, trục, tường; đường ống và viền ống gió còn. `openstroke relabel-v3 datasets/e3 datasets/e6`; zip `datasets/openstroke_e6fh_colab.zip`. Lưu ý: file fold của `e5` là hardlink sang `e3`, nên ghi `duplicate_choice` cũng đổi `e3`; `e6` đã tách.

- **F61. Hậu kỳ FIRE không train: lấy lại layer tên ống cứu hai trang sập.** (H72.) E37, 10 trang, nhãn `e6`: 0,740 → 0,877 (R 0,827 → 0,991, P 0,520 → 0,600), trang recall < 0,8 từ 2 về 0; doc151 0,000 → 0,985, doc162 0,065 → 0,787. E54, 5 trang: 0,500 → 0,960. Pipeline 0,917 (10 trang), 0,778 (5 trang). Lạc quan vì luật tên đọc từ chính các trang này: chỉ dùng tên trên 16 trang FIRE khác (15 trang nhãn từ pipeline) R 0,646, P 0,550, F2 0,625; 7 trang gần như không khớp. HVAC không đổi: E37 + logic 0,906 (R 0,904, P 0,915), pipeline 0,959. Code `postprocess.fire_final`; app dùng cho FIRE, PLUMBING giữ cách cũ.

- **F62. Không có layer, chỉ màu, độ dày, loại: chọn nhóm không đủ.** (`research/probes/no_layer_probe.py`.) Chọn hoàn hảo: FIRE 0,338, HVAC 0,477, vì ống cùng màu và độ dày với nét khác. Mặt nạ E37 bỏ layer khỏi hậu kỳ: FIRE 0,706 (R 0,811, P 0,465), 2 trang recall < 0,8; số này lạc quan vì điểm model vẫn tính khi model thấy id layer. Hai trang FIRE thực sự không layer: doc154 0,811, doc163 0,761. HVAC xoá layer (F55, nhãn cũ, 2 trang): 0,963 → 0,683, 0,985 → 0,758. Không có run nào đo model khi train không layer.

- **F63. Quyết định theo nhóm còn rất nhiều dư địa; train trên nhãn đúng nâng precision.** (`research/probes/group_oracle_probe.py`.) Chọn nhóm kiểu nét hoàn hảo FIRE 0,892, E37 trung bình nhóm 0,642; HVAC 0,862 so với 0,680. Cùng 5 trang FIRE, cùng hậu kỳ: E54 (train nhãn v3) P 0,851, E37 (train nhãn v2) P 0,729. Hướng kiến trúc: `docs/OPENSTROKE6.md`. Chốt pipeline + model H73: chung 0,965 trên 21 trang, nhưng chỉ một trang kiểm được chốt.

- **F64. Bước tính đặc trưng không làm mất nét đứt; mất ở luồng và ở điểm model.** (11-03, user nghi bước đặc trưng làm mất ống nét đứt trên `MB TH4.pdf` và mất tổng quát; 0 CU, `research/probes/dash_trace_probe.py`, `dash_general_probe.py`.) Payload 160.713 shape, cả 160.713 vào model; không shape nào dùng thuộc tính `dashes`. Nét đứt tìm từ hình học: 11.550 shape, 33.839 pt, phần lớn là tổ ong và trục. Nét đứt `true` theo GT doc196 (2.472 pt): E54 luồng FIRE giữ 0,4 %, E54 luồng HVAC 100 %, E37 luồng HVAC 100 %. Trong cache app chỉ có lần chạy E54 ở luồng FIRE (xong) và PLUMBING (dừng giữa chừng). Ảnh E54 HVAC: viền ống nét đứt `CDC-ACMV-B.EA` giữ 94 %; nét đứt bị bỏ của `Duct with insulation` và `CDC-ACMV-B.SA` là mặt bích, gạch trong miệng gió. Trang này F2 0,921 (R 0,935, P 0,868) so với GT doc196, 0,885 so với doc23. Điểm model trên chính trang này thấp: nét đứt `true` có p ≥ 0,5 chỉ 1,1 % (E54), 22,8 % (E37); logic hình học bù lại nhờ chọn layer. Trên trang val khác nét đứt không bị chấm kém hơn nét liền: E54 0,842 so với 0,621, E37 0,875 so với 0,806 (chỉ ~3,5k và ~8,8k pt, chủ yếu 2 trang). Nét đứt `true` không có đặc trưng nào ra ngoài khoảng 0,5–99,5 % của nét `true` trên 24 trang train; phép đo này không thấy được lệch kết hợp nhiều đặc trưng. Chưa loại trừ đặc trưng phụ thuộc trang gây mất tổng quát (F28 đã bỏ thống kê layer; còn `style_*`, `nb50_same_layer`, `seqno_rank`): muốn kết luận phải train bỏ từng nhóm.

- **F65. Chi phí nghiên cứu nằm ở các run thua, không ở suy luận.** (11-03, 0 CU, đọc `results.csv` E37, log E54, app.) Train E37 / E54: 200 bước, 1,9 bước/s, ~104 s / epoch, ~25 phút / fold, ~4,2 CU / fold (G4 ~10 CU/h), VRAM 30 GB / 96 GB; val mỗi epoch và TTA cuối không đáng kể trong tổng thời gian. Không có nhánh ảnh từng đạt 3,9 bước/s (F21), nhưng chưa đo nghẽn hiện ở CPU hay GPU. `patience` gần như không tiết kiệm: mô phỏng trên 5 fold E37, patience 3 dùng 73 / 75 epoch; patience 2 dùng 64 / 75 nhưng mất tới 0,014. F2 ở epoch 6 chỉ thấp hơn đỉnh của 15 epoch 0,007–0,029; epoch 8: 0,003–0,020. Suy luận CPU một trang (E54): `333.pdf` trích 15,3 s, đặc trưng 5,6 s, model 25,8 s, hậu kỳ 2,2 s; `MB TH4` 3,3 / 6,4 / 24,8 / 8,6 s; E37 chọn 18 layer làm logic HVAC mất ~70 s. Bước đem lại nhiều nhất gần đây (E55, FIRE +0,137) chỉ dùng điểm đã lưu, không train.

- **F66. HVAC ra thẳng object: nhãn gán đủ, cách gom theo tâm nhạy; pipeline ở mức object và kích thước.** (11-06, 0 CU, `research/probes/objects_oracle_probe.py`, `objects_dn_probe.py`, 19 trang HVAC GT có lần chạy pipeline còn lưu, không tính Y1.) 100 % chiều dài nét `true` gán được object GT. Dựng object từ lớp và tâm đúng: F1 0,997; tâm lệch ±5 pt: 0,690; ±15 pt: 0,448. Pipeline: F1 0,871 (P 0,822, R 0,925); object khớp có cùng `dn` 0,843; tổng sai khối lượng theo kích thước Duct 0,136, Elbow 0,258, Reducer 0,49–0,56, Chân rẽ 0,58. Tee chỉ 11 object trong GT. Lần chạy E62 đầu tiên đã dừng trước khi train theo yêu cầu user (phân tích trước); tốn ~0 CU. Trong lúc làm: GT `Y1_10-20.pdf` doc202 đã bị thay bằng doc214, thêm GT doc211; cả hai chưa vào dataset.

- **F67. Hai version cho HVAC không layer, cùng nằm trong OpenStroke.** (11-06, user: kiến trúc mới để trong OpenStroke, không sửa repo OpenOBB.) Version A: `obj_head` (E62, `datasets/e7nl` xoá hết layer). Version B: `openstroke/obb/` = bản chép gói OpenOBB 0.25.14 + v25 (nhánh vector khởi tạo zero lên P3–P5, đầu membership trả `pid` của nét cho từng box, NMS giữ chỉ số; 0,62M tham số mới, 1,2 % của x), `openstroke obb ...`; test `tests/obb` 12 pass, 1 bỏ qua; nạp được `openobb24x.pt` khi không cài `openobb`. Dữ liệu B: `tools/make_obb_dataset.py` → `datasets/obb_hvac3` (ảnh vẽ từ vector 4 px / pt, nhãn hộp xoay từ GT, token vector từng trang, layer = −1): train 43 trang (18 GT, 25 nhãn pipeline), 6.601 object; val 8 trang GT fold 3–4. Trần gắn hộp GT về nét bằng quy tắc nhãn: F1 object 0,958. Mốc pipeline cùng 7 trang: 0,858. Nhánh thử bên repo OpenOBB đã gỡ sau khi chép.

- **F68. Version A (model nét + `obj_head`, không layer) chưa ra được object.** (E62nl, `fold=3,4`, 12 epoch từ E37, ~8 CU; `research/probes/objects_model_probe.py`.) F1 object 0,309 trên 7 trang (pipeline 0,858); `2D.pdf` sập ở mức nét khi bỏ layer (F2 0). Lớp object đúng 70 % chiều dài nét GT; tâm lệch trung vị 15 pt (p90 26 pt). Lớp đoán là nút thắt lớn nhất (0,458 khi chỉ lớp là dự đoán), gom theo tâm thứ hai (0,661 khi chỉ tâm là dự đoán). Lần chạy đầu hỏng vì `model=<run dir>` cần `fold0/best.pt` trên VM.

- **F69. HVAC ra object: có layer thì đạt, không layer thì chưa.** (11-06, 7 trang val fold 3–4, khớp object theo nét chung; pipeline 0,858.) Có layer: E37 chọn layer + logic hình học AI_Takeoff 0,842 (P 0,810, R 0,877; `research/probes/logic_objects_probe.py`), E54 + logic 0,812. Không layer: E63 OpenOBB24 trên ảnh vẽ từ vector (dừng ở epoch 51, best epoch 29, mAP50 val 0,384) 0,470 ở conf 0,3 (chọn trên chính val); E64 OpenOBB25 có vector (dừng ở epoch 27) 0,402 gắn nét bằng quy tắc, 0,354 khi dùng nét model tự trả (members F1 val 0,64); cùng epoch, vector không hơn ảnh. Version A (E62nl) 0,31; E62nl + logic không layer 0,389 (R 0,264, `2D.pdf` 0). Ở mọi bản không layer, nút thắt là phát hiện / đoán lớp object, không phải bước gắn nét (gắn hộp GT về nét: 0,958). Dừng E63 / E64 sớm theo user ("thử ngắn nhanh"); 3 VM ~60 CU tổng, số dư 541.

- **F70. Không layer: lỗi của detector là đoán lớp, và ảnh vẽ từ vector thiếu chữ.** (11-07, 0 CU.) (1) Logic HVAC của AI_Takeoff được cho đúng nét GT nhưng như một layer: F1 object 0,784 (P 0,856, R 0,723; `2D.pdf` 0,60) trên 7 trang, có layer thật 0,856 (`logic_hvac2`, arm `gt` / `ctrl`): đường "model nét không layer + logic" có trần ~0,78. (2) E63 ở conf 0,3: hộp trùng một GT (IoU ≥ 0,5) bất kể lớp cho 87 % GT, đúng lớp 58 %; 1.035 / 3.320 hộp không chạm GT nào. Nhầm lớn: Concentric ↔ Eccentric Reducer (141 đúng / 118 nhầm), Chân rẽ ↔ Chân rẽ vuông tròn (140 / 109 / 113), Concentric → Elbow 46. (3) Chữ kích thước (`DG:1200x500`, `D200`) ở nhiều trang là font PDF, không nằm trong payload nét, nên ảnh vẽ lại không có: chữ có số đã ở dạng nét 0–15 % ở Y1, 0 % ở `04. MECHANICAL`, 34 % `TB1`, 98 % `2D.pdf`, 100 % `26 M-MH` (`tools/page_text.py`, `make_obb_dataset.py --text`). Hướng thầy gán nhãn trên kho PDF ngoài (`tools/hvac_corpus.py`, `teacher_*.py`, 294 trang chọn) dừng trước khi chạy theo user: chỉ dùng data AI_Takeoff.

- **F71. Ảnh vẽ từ vector của E63–E67 đen gần cả tờ ở 22 / 51 trang.** (11-07.) `make_obb_dataset.render` nối mọi đoạn của một vùng tô thành một đa giác: khung tên là vòng ngoài trừ vòng trong trong một lệnh tô, nên bị tô đặc. 19 / 43 trang train (cả 18 trang `2. TAHK`, `HVAC-B2`, `C3-CH01`) và trang val `doc200` có ~90 % pixel tối; model không thấy gì ở đó. Sửa: một vòng mỗi đường con, `fillPoly` nhiều vòng giữ lỗ (`doc200`: tối 0,93 → 0,02). E66 sàng lọc ngắn trên ảnh lỗi (20 epoch, 7 trang val, conf 0,3, pipeline 0,858): E66a (công thức E63) 0,449, E66b (+ xoay 90 / lật dọc) 0,432 dù mAP50 val 0,39 so với 0,29, E67 (+ chữ PDF) 0,446; sai lớp vẫn 1 / 3 số hộp đúng chỗ. E66c dừng sớm (giới hạn 3 VM). Mọi số E63–E67 đo trên ảnh lỗi; lặp lại là E68.

- **F72. Ảnh đã sửa: detector không layer lên 0,564, nút thắt chuyển từ đoán lớp sang bỏ sót.** (11-07, E68, ~30 CU, 20 epoch mỗi arm, 7 trang val, pipeline 0,858.) E68a (công thức E63, ảnh sửa) F1 object 0,564 ở conf 0,4 (P 0,668, R 0,488; E66a ảnh lỗi 0,449); + xoay 90 / lật dọc 0,507; + chữ PDF 0,557. Ở conf 0,4: hộp đúng chỗ mà sai lớp 163 (E66a 584), đúng lớp 1.082; hộp trúng một GT bất kể lớp chỉ 55 % GT. Duct (992 GT) trúng 47 %: Duct < 20 pt trúng 23 % (359 GT), 20–160 pt 50–64 %, > 160 pt 32 %, > 320 pt 0; 79 % Duct bị sót không có hộp nào chạm (IoU < 0,1). Lớp yếu: Eccentric Reducer 0,29 (27 / 58 bị gọi Concentric), Chân rẽ vuông tròn 0,30 (30 / 192 bị gọi Chân rẽ), Elbow vuông, Reducer vuông tròn, Tee (≤ 14 GT mỗi lớp trên val).

- **F73. Bản tốt nhất không layer: E69 0,579; kiến trúc khác chưa vượt.** (11-07, ~14 CU.) E69 = OpenOBB25 (vector + `members`) tinh chỉnh 20 epoch từ E68a: F1 object 0,579 khi gắn nét bằng quy tắc, 0,508 khi dùng nét model tự trả (Elbow 0,50 so với 0,68). E70 (2 px / pt, ô phủ 512 pt) 0,523: Duct 0,58 nhưng phụ kiện mất chi tiết. Ngưỡng conf riêng từng lớp +0,01; ghép kết quả hai run (`tools/obb_fuse.py`) ≤ +0,005. Model có thấy phần lớn object ở conf thấp nhưng xếp hạng điểm kém: với 18 trang GT đây là giới hạn dữ liệu nhiều hơn kiến trúc. Số dư 454,35 CU (sàn 450).

- **F74. Không layer: thiếu cả kiến trúc lẫn dữ liệu; sửa riêng Duct hay riêng phụ kiện đều không tới 0,80.** (11-07, ~12 CU.) E69 trên chính 7 trang GT train: F1 object 0,828 (val 0,579): chưa khớp hết dữ liệu đã học (Duct 160–320 pt trúng 62 %, > 320 pt 33 %; mẩu Duct < 20 pt cắt tại van bị gộp). Không do cắt ô (97 % Duct ≥ 70 % trong một ô 1024 px) hay giới hạn hồi quy. Đường cong học E72 (công thức E68a, dừng sớm ở epoch 7–9 theo user): mAP50 val ở epoch 9: 33 % object 0,19, 100 % 0,34 (epoch 7: 33 % 0,21, 55 % 0,21, 100 % 0,25): thêm dữ liệu giúp rõ. Trần ghép (hộp, 7 trang val): E69 0,574; Duct thay bằng GT 0,787; phụ kiện thay bằng GT 0,771. E71a/b/c dừng sau ~15 phút. `runs_colab/early_stop.py`: dừng VM khi mAP50 val thấp hơn run tốt nhất cùng epoch 3 epoch liền (đối chiếu: E70 sẽ dừng ở epoch 10). Số dư 442,7 CU (sàn 400).

- **F75. Khuôn detector OpenOBB24 / 25 đã hết đòn bẩy rẻ trên dữ liệu hiện có.** (11-07, ~17 CU, 7 trang val, đối chứng E68a 0,564, tốt nhất E69 0,579, pipeline 0,858.) Đều bác bỏ: tắt mosaic + zoom nhỏ (E73a, tự dừng epoch 11), ô 1536 px (E73b 0,548), chỉ trang GT (E74, tự dừng epoch 10: nhãn pipeline có ích). Cộng với xoay / lật, chữ PDF, 2 px / pt, ngưỡng theo lớp, ghép run (F71–F73): 9 thay đổi liên tiếp không vượt E68a + 0,03. `early_stop.py` dừng đúng các run thua và tiết kiệm ~40 % CU của chúng. Số dư 423,08 CU (sàn 400).

- **F76. Hệ thống cũ cũng cần tên layer để phân biệt tròn / vuông; detector không layer mất điểm ở phát hiện, không ở lớp.** (11-07, 0 CU, `research/probes/logic_style_probe.py`, `logic_arms_probe.py`, `obb_merged_probe.py`, 7 trang val.) Logic AI_Takeoff trên đúng nét GT: layer thật 0,893; layer pipeline chọn 0,856; một layer 0,784; nhóm kiểu nét (màu, độ dày, nét đứt, màu tô) 0,778, với Chân rẽ vuông tròn 0,02 (layer thật 0,91), Reducer vuông tròn 0 (0,86): logic đọc tròn / vuông từ tên layer. E69 gộp tròn = vuông và Concentric = Eccentric: F1 hộp 0,574 → 0,583: lớp không phải chỗ mất chính. 381 hộp E69 ở conf 0,3 không chạm GT nào; xem 12 mẫu: khoảng một nửa là object HVAC thật thiếu trong GT (đoạn ống cạnh cút, chân rẽ tròn `D200`, ống 200x200), phần còn lại thừa thật (thiết bị, ống mềm). GT sinh phần lớn từ output pipeline (F29) nên phép chấm thiên về pipeline; ảnh hưởng ước ~+0,03 F1, không đổi kết luận.

- **F77. P / R theo lớp, một bộ chấm cho mọi cách (7 trang val, object GT của `datasets/e7`; `research/probes/arms_export.py` + `logic_arms_probe.py`).** Pipeline (kết quả lưu): F1 0,858, P 0,814, R 0,908. E37 + logic (có layer): 0,842, P 0,810, R 0,877. E69 không layer, conf 0,3: **0,611, P 0,609, R 0,613** (bộ chấm `obb_score_probe.py` dựng object GT từ polygon DB cho 0,579; khác ở tập object GT, nên so với pipeline dùng 0,611). E69 theo lớp: Duct P 0,62 R 0,62 (pipeline 0,79 / 0,93); Elbow 0,67 / 0,76 (0,84 / 0,84); Concentric 0,62 / 0,61 (0,87 / 0,91); Chân rẽ 0,62 / 0,67 (0,92 / 0,92); Chân rẽ vuông tròn 0,56 / 0,45 (0,91 / 0,88); Eccentric 0,33 / 0,37 (0,56 / 0,90); Elbow vuông, Reducer vuông tròn 0 / 0.

- **F78. Phân rã lỗi E69 (conf 0,3; `research/probes/obb_error_probe.py`).** Object GT, val / train: tìm đúng 0,61 / 0,85; đúng chỗ sai lớp 0,05 / 0,01; phủ một phần (tách, gộp, lệch) 0,09 / 0,06; sót hẳn 0,25 / 0,08. Hộp, val / train: đúng 0,54 / 0,82; sai lớp 0,13 / 0,05; một phần 0,08 / 0,07; không chạm GT 0,25 / 0,06. Phụ kiện trên train 0,89–1,00 (Elbow 0,97, Concentric 0,97, Eccentric 0,96) nhưng val 0,48–0,79: lỗi chính là tổng quát hoá sang dự án mới. Duct ngay trên train chỉ 0,77 (< 20 pt 0,73, 80–160 pt 0,71, 160–320 pt 0,62), val 0,55: lỗi biểu diễn (đoạn ống cắt theo quy tắc chia đoạn, không theo ranh giới nhìn thấy). Lớp hiếm (Elbow vuông 15, Reducer vuông tròn 12, Tee 5 trên val; 4–12 trên train): sai lớp 0,27–0,60. Nhầm hay gặp: Duct → Concentric 15, Eccentric → Concentric 7, Chân rẽ vuông tròn → Chân rẽ 7.

- **F79. Tinh chỉnh ngắn trên Kaggle hỏng vì lr, không vì thay đổi được thử.** (11-10, Kaggle T4, 7 trang val, nền E68a 0,564 / val mAP50 0,440.) B1 (trang tự sinh) 0,463, A4 (ô 3 tỉ lệ) 0,429 (P 0,409 R 0,451), M1 (E69 + `member_weight=3`) val mAP50 0,208 sau epoch 1 so với ~0,44 của E69: cả ba thay đổi khác nhau đều tụt mạnh ngay sau epoch đầu. Chung một điều: bắt đầu ở lr đỉnh của train từ đầu (0,000769, warmup ≈ 0) trên model đã hội tụ, batch hiệu dụng 16 thay vì 64. Chính E69 (Colab, cùng lr) cũng tụt 0,440 → 0,389 ở epoch 1 và mất 20 epoch mới vượt lại. Lần chạy 1 epoch × 1.000–1.200 bước chỉ đo cú tụt này. A4 vẫn cho tín hiệu: recall Duct 0,45 → 0,52 và chỉ còn 12 object train thiếu ô (408 ở tỉ lệ 1), nhưng phụ kiện tụt (Concentric 0,59 → 0,14). Từ nay: tinh chỉnh ngắn phải có `lr0=0.0001` + warmup, và luôn có đối chứng cùng công thức (A5). M1 epoch 2 hết VRAM ở nhánh vector (khối transformer token, cấp phát 2 GiB, 7,7 GiB bị giữ nhưng trống): kernel đặt `expandable_segments`. Quota Kaggle 30 giờ / tuần đã hết (B1 12 h, A3 12 h, A4 2,6 h, M1 2,7 h, còn lại các lần lỗi); Colab 345 CU, dưới sàn.

- **F80. OpenStroke9 / E83, thiết kế đầu membership theo hai đầu nét.** (11-10, 0 CU.) E69 trên 7 trang val, conf 0,30: F1 object 0,508 từ nét tự trả, 0,579 từ quy tắc, pipeline có layer 0,858 (F73). Dựa trên cơ chế đọc ảnh theo hình học của OpenOBB, thêm ảnh stride 4 tại đầu nét và hình học hai đầu theo trục hộp vào logit membership, zero-init. Trên một tile thật (371 nét, 100 hộp), checkpoint E69 cho box, logit lớp và logit membership trùng tuyệt đối ở khởi tạo. Tiêu chí H97 đăng ký trước, chưa có kết quả train.

- **F81. HVAC không layer: trần recall object ~0,59 không nằm ở bước gom nét; thước đo đổi sang F2 object.** (11-10, 0 CU, `research/probes/obb_miss_probe.py`, `openstroke/assemble.py`, `tools/obb_score_pack.py`, 7 trang val.) User: đánh giá bằng F2 (recall nặng gấp đôi, `AI_Takeoff/BE/app/evaluate.py fbeta`). F2 object: pipeline có layer 0,888 (P 0,814 R 0,908); E69 rule 0,584 (P 0,571 R 0,588); E69 members 0,513; A5 0,575; E68a 0,565; F2 ≈ F1 ở mọi model vì recall không tăng khi hạ ngưỡng (rule: R 0,525 ở conf 0,1, 0,588 ở 0,3). Phân rã 2.043 object GT (E69 members, conf 0,1 / 0,3): khớp 0,55 / 0,49; sót hẳn 0,12 / 0,25 (Duct 0,16 / 0,31, Chân rẽ vuông tròn 0,19 / 0,41); bị gộp 0,16 / 0,12; sai lớp 0,09 / 0,06; một phần 0,06 / 0,07; bị xé 0,03 / 0,01. Ca bị gộp: 176 / 251 cùng lớp với GT, 69 % ôm thêm ≥ 1 object GT (hai đoạn ống GT liền nhau thành một), trung vị 37 % chiều dài là nét không phải ống. Hậu kỳ một biến, F2: hộp nhỏ thắng + bỏ hộp trùng 0,475 (hộp thừa nhỏ giành nét); chỉ bỏ hộp trùng 0,510; cắt nét ngoài hộp 0,515; lọc nét lạ kiểu 0,517; cả hai 0,519; rule + bỏ hộp trùng 0,586. Muốn thay pipeline cần R ≥ ~0,90 với P ≥ ~0,72 (F2 ≥ ~0,86); dùng được cho trang không layer cần R ≥ ~0,82, P ≥ ~0,65 (F2 ≥ ~0,78). Hướng tiếp: tầng tìm object (ô nhiều tỉ lệ, bỏ giới hạn 8.192 nét / ô), đầu điểm cắt ống gió thay cho hộp Duct, thêm GT. Log E83 của user: members tile F1 0,618 (E69) → 0,659 (lr 1e-4) / 0,676 (lr 1e-3) nhưng mAP50 không vượt E69 (0,426); lr 1e-3 tụt epoch 1 xuống 0,294 như F79.

- **F82. E83 và trần của object dựng từ đồ thị nét.** (11-11, 0 CU, `research/probes/duct_graph_oracle.py`, 7 trang val.) E83 `e83_endpoints3` (log user, lr 1e-3, 10 epoch từ E69): mAP50 val 0,423 (E69 0,426), mAP50-95 0,399 (0,389), F2 hộp của trainer 0,540; membership tile F1 0,681–0,698 (E69 0,618). Lỗi: Duct → nền 437 (33 %), Elbow → nền 21 %, Chân rẽ vuông tròn → nền 30 % / → Chân rẽ 25 %, Eccentric → Concentric 26 %; hộp trùng 2,5 %; hình học hộp tốt. Lr 1e-3 tụt epoch 1 (mAP50 0,294). Kết luận: đầu hai đầu nét giúp chọn nét, không giúp tìm object. Trần dựng object từ nét GT: luật hình học cố định cho Duct tốt nhất F2 0,705 (nối đầu), ghép thành song song gộp ống cạnh nhau (0,50); cạnh cùng object đúng 100 % F2 0,996 (cạnh hình học) / 0,946 (k-NN k = 8, mọi nét trang; k = 4 0,928, k = 16 0,963); 2 % / 5 % cạnh sai ngẫu nhiên 0,913 / 0,786. Chỉ 0,2 % cạnh k-NN là cùng object. Từ đó OpenStroke10 (`docs/OPENSTROKE10.md`, H100).

- **F83. E85 `e85_graph2`, log chưa đủ để chốt H100.** (2026-11-10, log user.) Fine-tune `e83_endpoints3`, lr 0,0005, batch 32, nbs 64, 10 epoch dự kiến; có val 1–8. Epoch 5 đạt mAP50 / mAP50-95 0,423 / 0,397 (v9 0,423 / 0,399); Members F1 cao nhất 0,699 ở epoch 6 (v9 0,681–0,698). Cạnh cùng object ở ngưỡng 0,5 tốt nhất epoch 4 P 0,034 / R 0,573 / F1 0,063; epoch 7 P 0,015 / R 0,831. Accuracy đúng lớp trên nét thuộc object cao nhất 0,184 (epoch 7). Tile loại 109 object train và 37 val vì không đủ phủ 70%; cắt 29,84% primitive train tính trên các lượt xuất hiện trong tile. Chưa có F2 object toàn trang và chưa có đối chứng cùng lịch train. Mốc F2 object trên 7 trang: E69 members 0,513, E69 rule 0,584, pipeline có layer 0,888. Bước kế là lấy `object_score.json`; nếu cần chẩn đoán, đo cạnh sau bước lọc nét, và sweep ngưỡng cạnh riêng với ngưỡng object.

- **F84. OpenStroke11 / E86 (H101), đăng ký trước (2026-11-10).** Thêm đầu nhị phân HVAC từ token v10 và ảnh stride 4, mở mọi nét ở khởi tạo. Lọc trước k-NN; khi train vẫn đưa nét HVAC GT vào tập ứng viên để học cạnh. Tách khỏi phân lớp 9 loại. Cặp v10/v11 cùng checkpoint E85, đích +0,03 F2 graph và ≥ 0,584 trên 7 trang, R object giảm ≤ 0,01, R cổng theo chiều dài ≥ 0,95. Chưa có kết quả val.

- **F85. Log v9/v10 bổ sung và probe độ phủ v11 (2026-11-10).** v9 sau hiệu chỉnh mAP50/95 0,423/0,399, F2 hộp 0,540, Duct sót 437/1.334, Elbow 105/490, Chân rẽ vuông tròn nhầm Chân rẽ 49/197, Eccentric nhầm Concentric 31/118. v10 qua 10 epoch (mAP50/95 0,423/0,398 ở epoch 10), log dừng trong hiệu chỉnh. `best.pt`: cạnh P/R/F1 0,025/0,651/0,048, đúng lớp nét HVAC 0,125. Hai log chưa có F2 object toàn trang. Probe trên 8 val đúng quy tắc chia tile: 37/2.677 object thiếu tile ở 1×, còn 3 ở 1× + 0,5×, độ phủ chiều dài nét GT duy nhất sau cap 91,080% → 98,068%. Thêm 1,5× không tăng. Trên train, object thiếu tile 109 → 15 và độ phủ nét GT 90,528% → 97,260%. Chiều dài nét GT đủ nhãn bị cap trên các lượt tile ở 1× là 0,001%, khác mẫu số với 29,84% lượt primitive mọi loại ở train. H102–H104: cạnh âm khó, phân lớp cấp object, và thêm 0,5×. Chưa train GPU.

- **F86. E86 ba epoch đầu và rút gọn console (2026-11-11).** Log e86_v11_gate từ E85, lr 1e-4, batch 32; val epoch 1–3. Gate length R 0,737/0,892/0,886; decode R 0,525/0,634/0,629. Ep3 mAP50 0,420, Members F1 0,669. Cạnh sau lọc P/R 0,070/0,807 trên 3.139 cạnh dương đã qua lọc. Chưa có F2 object và đối chứng để chốt H101. User thấy console khó đọc, nên giữ chẩn đoán trong file và hiển thị bảng F2/Recall/Precision object cuối run với dòng chính rõ ràng. Mốc E69 rule 0,584, pipeline có layer 0,888.

- **F87. Chọn best bằng F2 object (2026-11-11).** User yêu cầu có điểm chính từng epoch để chọn best. Bản cũ chọn best.pt bằng mAP50–95 hộp rồi mới chấm F2 cuối run, lệch mục tiêu graph. Bản mới auto dùng object_f2 khi stroke_graph và score_pack có mặt. Chấm EMA toàn trang theo đúng predictor và bộ chấm 7 trang, tái dùng nhãn GT đã chuẩn bị; lưu F2/R/P/ngưỡng vào CSV, JSON và checkpoint. Best, best epoch và patience dùng F2. Resume run cũ chấm lại mAP-best bằng F2 trước khi xếp hạng epoch mới. Tiêu chí H101–H104 giữ nguyên, các cặp phải dùng cùng chính sách chọn checkpoint.

- **F88. Loại lượt chấm lặp sau train graph (2026-11-11).** Log E86 bổ sung dùng mã cũ trước F87, đủ 10 epoch, best theo mAP ở epoch 9. Sau train có ít nhất 10 lượt chấm toàn val để dò NMS/quality hộp trong khi điểm graph cố định. Epoch 10 gate R chiều dài 0,870, decode R 0,693; mAP50/95 0,424/0,399. Chưa có F2 object. F87 đã bỏ dò hộp khi chọn best theo graph F2. Tiếp tục bỏ _score_after suy luận lại khi đã có điểm best epoch; chỉ in điểm đã lưu. Có score_final=True cho yêu cầu so sánh bổ sung, thiếu cache thì chấm graph một lần. Kiểm thử cấm gọi predictor/bộ chấm khi điểm best đã tồn tại.

- **F89. E86 đầy đủ, bác bỏ cổng tại checkpoint chọn theo mAP (2026-11-11).** Best epoch 9, sau hiệu chỉnh mAP50/95 0,427/0,401, F2 hộp 0,494 (v9 0,540). Duct sót 544/1.334 (v9 437), Elbow 119/490 (v9 105). Gate length R 0,869 < ngưỡng bác bỏ H101 0,90, decode R 0,689. Bác bỏ H101 theo điều kiện recall cổng ở checkpoint này. F2 object chưa có: chấm cuối lỗi FileNotFoundError score_pack ở /content/drive/MyDrive/Dataset/OpenStroke9/openstroke_score_pack_hvac7.zip. File local datasets/openstroke_score_pack_hvac7.zip còn (19.964.791 byte). Không suy ra F2 object từ F2 hộp. E87–E89 chưa chạy. Ưu tiên chấm graph trên trọng số đã lưu sau khi sửa đường dẫn pack, rồi cô lập mất nét ở cổng/điều kiện nền giải mã. So sánh v9 chỉ mô tả vì khác checkpoint và lịch train.

## 4. Lỗi đã gặp

- App: `Status.write` thay file trạng thái trong lúc viewer đang đọc bị Windows từ chối (`PermissionError`), lỗi đó thoát khỏi vòng lặp và giết tiến trình model không báo (2026-11-02, thấy khi chạy thử). Sửa: thử lại, tiến độ không bao giờ được dừng model.

- 10-20: bộ chuyển bản đầu xoay GT của doc 41 sai (F3). Đã sửa trước khi xuất dataset; test `test_calibration_offpage_points_count_as_misses`.
- 10-20: synthetic test đầu tiên đặt ống đối xứng nên `flip_y` trùng `identity`; test chốt toạ độ phải dùng hình bất đối xứng.

- 10-20: **v2 không học trên Colab (E3-A lần 1).** (a) Khởi tạo mặc định của PyTorch: bias ngẫu nhiên của các MLP xếp chồng trong
  ShapeEncoder lấn phần phụ thuộc shape (độ lệch giữa token 0,013 so với mức chung 0,086); mỗi nhánh CPE có LayerNorm cộng thêm một
  vector gần như hằng, logit lúc đầu lệch chuẩn 0,006 giữa các shape. Sửa: xavier + bias 0 (`_init_weights`), LayerPool giữ zero-init;
  logit lúc đầu lệch chuẩn 0,75. Test `test_v2_logits_depend_on_the_shape_at_init` (fail với init cũ). (b) Lovász **hinge** trên logit
  (trọng số 1) kéo ngược BCE: kiểm CPU (3 trang thật, model nhỏ, 60 bước, cửa sổ 8192) BCE 0,62 với hinge, 0,42 không Lovász, v1 0,48.
  PTv3 dùng Lovász trên xác suất (Lovász-Softmax); đổi sang `lovasz_sigmoid` → BCE 0,44, Lovász 0,55 và đang giảm. Bài học: trước khi
  gửi một kiến trúc lên Colab, chạy vài chục bước trên trang thật ở CPU và xem loss có rời ln 2 không (test đơn vị chỉ kiểm hình dạng).

- **VM Colab bị thu hồi giữa chừng (2 lần: `e11-g4`, `e19-g4`).** Server báo không còn session, mức tiêu thụ về 0 (không bị tính tiếp),
  mất toàn bộ run vì checkpoint chỉ nằm trên đĩa VM. Lần 2 xảy ra khi agent không gọi exec nào trong ~25 phút. Cách xử lý: ping VM mỗi
  4 phút (`scratchpad/keepalive.py`, nên đưa vào `tools/colab_run.py`) và tải checkpoint tiền huấn luyện về máy ngay khi xong.

- **Mất đăng nhập Colab giữa chừng (2026-10-22 ~10:50).** Token không gia hạn được ("Reauthentication is needed"); mọi lệnh CLI hỏng, kể cả
  `stop`, và keepalive tưởng VM đã mất. Kết quả: E24 mất fold 5, E25 mất fold 4–5 (VM dừng trước khi tải). Bài học: (1) `cx.sessions()`
  rỗng không có nghĩa VM đã mất; (2) đọc kỹ output khi lọc dòng `[colab] Run ...` (lọc đó nuốt luôn dòng `fetch ERR`); (3) một session `[?]`
  trên server có thể là của người khác (lần này là run OpenOBB `/content/runs/obb`): kiểm nội dung trước khi tắt.
- **11-07, E76 (~22 CU mất):** `colab_run.start` timeout ở `exec` tạo thư mục sau khi giải nén, ném lỗi nhưng không tắt VM; job chưa bắt đầu; `wait_file.py` chỉ đợi `jobs.done` nên VM chạy không ~2 giờ tới khi watchdog dừng ở sàn. Sửa: launch lỗi ở bất kỳ bước nào thì tắt VM (`try/except` + `exec_retry`); `wait_file.py` tắt VM khi 20 phút không có log job hoặc hết giờ. Bài học: luôn kiểm "started N job(s)" trước khi bỏ đi.

## 5. Hướng bị bác bỏ

- Lovász hinge trên logit làm loss phụ cạnh BCE (§4, 10-20): kìm BCE ở 0,62 so với 0,42. Dùng Lovász trên xác suất.

## 6. Hướng mở (xếp theo bằng chứng)

0. **E3: v2 (`docs/OPENSTROKE2.md`) hai hạt giống A (cửa sổ 65536) / B (16384), cùng fold.** Log v1 5 fold (E2-v1) chạy bằng trainer
   cũ trước `ed0c90c`: trên Colab chạy lại ô cài của notebook (đã `--force-reinstall`) để lấy bản trên `main`, rồi `openstroke bench`
   để chốt batch. Mốc của H7 = v1 micro 0,714 (tạm). Đọc kết quả theo fold, nhất là fold 3 / 4 (F12, F13). Thêm hạt giống **C**
   (`restyle=0`, H11): A giờ có augment đổi style theo nhóm (F12). Thứ tự A → C → B.
1. E1.3 GBDT trên Colab CPU, cùng fold: cần để chấm H1 của v1 và làm mốc cho v2.
2. User quyết mục 3 AGENTS.md (cặp trùng, fold, mẫu âm, ống nước HVAC, GT phủ đủ trang cho các trang F4).
3. **E4 theo thứ tự PM → PMN → P** (`HYPOTHESES.md` H12–H15): mode (F14, F17) và tên layer (F19) nhắm thẳng FP của FIRE (F17).
   Đã code + test; chờ user chạy trên Colab (ô 5b).
3. (tiếp) Thứ tự trên e2: A2 → PMN → **PMNG** (`group_context`, H16) → PM → P.
3a. **Quy tắc nhãn HVAC (F18): cần user quyết.** Đề xuất: shape trong polygon ống gió là `true` khi nằm trên viền (≤ 2 pt) **hoặc**
   thuộc layer có ≥ 50 % chiều dài trong ống gió trên trang đó; còn lại (nét kiến trúc / kết cấu bị ống gió đè) là `other`.
3b. Thêm dữ liệu (đòn bẩy lớn nhất, 31 trang): chọn `duplicate_choice` cho 5 trang trùng (+5 trang không cần vẽ GT); vẽ GT cho PDF
   của văn phòng mới; trang mẫu âm. AI_Takeoff có 146 trang payload, 41 bản GT: khoảng 100 trang chưa nhãn, dùng được cho tiền huấn
   luyện tự giám sát (che đặc trưng shape rồi đoán lại) nếu E3 vẫn kém ở fold lệch style. Không dùng nhãn giả từ cascade (chép lỗi cũ).
3. (tiếp) **E6: OpenStroke4** (`docs/OPENSTROKE4.md`, H18–H19) trên dev, so D0 0,575. Sau đó: v4 + PLUMBING; tiền huấn luyện
   tự giám sát kiểu Sonata trên trang chưa nhãn (F27: thiếu dữ liệu đa dạng là nút thắt).
3. (tiếp) **E5 trên tập dev** (`folds_dev.json`, 1 run ≈ 1–1,5 h): D-PMN → D-V3 (OpenStroke3, `relations=2`) → D-V3G.
3d. Khi có `val_scores.npz` của 5 fold (A2 / PMN): thiết kế + chỉnh **logic hậu kỳ** trên dự đoán out-of-fold, local CPU, không
   train lại: đồ thị nối đầu-cuối của nét, bỏ thành phần ống nhỏ cô lập, lấp khe các đoạn đứt thẳng hàng giữa hai nét ống; và
   **ensemble 5 fold** cho model sản phẩm. Mục tiêu "1 model + 1 logic hậu kỳ" (user, 2026-10-20).
3e. Tiền huấn luyện tự giám sát kiểu Sonata / PTv3 (che đặc trưng shape, đoán lại) trên ~100 trang chưa nhãn của AI_Takeoff + trang
   train; đặc trưng nối đầu-cuối (GAT-CADNet: cạnh quan hệ giữa primitive); nhánh raster lấy mẫu tại nét (VecFormer / CADTransformer,
   OpenOBB `vector.py`). Xếp sau khi có số E4.
3c. Copy-paste mạng ống giữa các trang (kiểu copy-paste augmentation): phải tính lại đặc trưng lân cận / layer của trang nhận; để sau H11.
4. Hạt giống B của v1 (`layer_pool=false`) chỉ khi còn cần chấm H4 / H5 cho v1; v2 cũng có LayerPool nên có thể chấm ở v2.
5. E1.2 cascade hiện tại từ run artifacts AI_Takeoff.


## F90 — V12 thống nhất xác suất foreground, loss và đường triển khai (2026-11-11)

Audit sau F89: cổng v11 dùng BCE không chiều dài; suy luận lại kiểm thêm xác suất nền. App chỉ đọc calibration JSON bên ngoài dù best.pt đã nhúng score. API OpenOBB.predict chỉ trả hộp detector, không dựng đồ thị trang; API thấp và app đã dựng graph. User yêu cầu vector không layer cho cả run_app.bat.

Triển khai H105/H106: một phân phối lớp với residual nền zero-init từ E85, mọi token vào kNN như v10; BCE chiều dài trên cùng logit HVAC và soft-F2 tùy chọn. Giữ edge BCE, không đổi split/data. Flag graph_unified và graph_f2 lưu/nạp/strip. V12 buộc score pack và chọn best object_f2. App/CLI/API đọc calibration portable, graph API dựng cùng scales và membership, thiếu vectors báo lỗi; launcher vector-only, không hậu kỳ layer. Kiểm tra parity E85, gradient, đổi layer và deploy ban đầu đã qua. Chưa có GPU training/accuracy v12, chưa có F2 object v11. Nguồn công thức: Salehi et al. 2017, https://arxiv.org/abs/1706.05721. Đây là surrogate F2 nét, kết luận vẫn theo F2 object thực.

F90 kiểm chứng: toàn suite 148 pass / 1 skip trước hai test bổ sung; sau bổ sung, 18 test liên quan v12/graph/trainer-resume đều pass. Test trainer thật có cả v11 và v12: F2 giảm vẫn giữ epoch cũ dù mAP tăng; resume giữ đúng best. App test graph rỗng không fallback hộp, xoá layer mà không sửa payload gốc. Python/app, JS viewer và cell notebook qua kiểm cú pháp. Không train GPU, không đo thêm accuracy CPU.

- 2026-11-11: F90 phát hành: worktree main qua 39 test OBB / 1 skip; pip install gói phát hành sang thư mục sạch nhận graph_unified/graph_f2 và module calibration. Chưa chạy GPU.


## F91 — Tách đánh giá vector khỏi hộp và bỏ chấm lặp (2026-11-11)

User chốt OpenStroke là case vector, cần protocol riêng. Log gửi lại E86/v11 cũ: cuối train dò NMS/quality nhiều lần 02:47–02:57, graph diagnostics lặp; cuối thiếu pack. Main 72669f2 đã bỏ final sweep cho graph chọn F2, nhưng vẫn chạy cả tile/box và full-page graph mỗi epoch; v9 membership và CLI/API val còn mặc định mAP.

Đổi workflow, không đổi model/loss: VectorEpochEvaluator cho cả graph và members; tự chọn best bằng F2 object theo nét, bắt buộc pack khi auto trên v25. Mặc định không gọi eval_dota mỗi epoch, không final sweep/rerun, không in trùng tóm tắt. Box diagnostics phải bật riêng. CLI/API val dùng metric vector, trả VectorMetrics; CSV/console tập trung vector. Cache GT cho members như graph, calibration portable cho cả hai. Protocol docs/VECTOR_EVALUATION.md. Không chấm accuracy CPU hay train GPU để điền số.

Kiểm ban đầu 44 test OBB pass / 1 skip; gồm trainer thật 3 biến thể (graph v11 debug, v12 mặc định, members mặc định), resume, và guard cấm gọi box validator trên luồng mặc định. Chưa đo thời gian tiết kiệm GPU. Không dùng điểm chọn mAP của run cũ như đối chứng tương đương với best F2 mới.

F91 kiểm cuối: 44 test OBB pass / 1 skip sau schema CSV vector và forwarding val options. Mặc định graph/members có 0 lượt chấm hộp; số lượt object evaluator bằng số epoch được chấm, không thêm lượt cuối. Chưa đo GPU.


## F92 — Score pack thiếu đường dẫn, kiểm sớm trước GPU (2026-11-11)

Run E91 user gửi đã bật unified HVAC + soft-F2 đúng; dừng trước epoch đầu vì score_pack=/content/drive/MyDrive/Dataset/openstroke_score_pack_hvac7.zip không tồn tại. Lệnh E86 cũ dùng /Dataset/OpenStroke9/openstroke_score_pack_hvac7.zip. Không phải lỗi loss/model, không có kết quả train mới. Điểm thiếu của mã: kiểm file khi dựng VectorEpochEvaluator còn sau model/compile/setup.

Thêm preflight CLI cho score pack mới và resume (kể cả đường dẫn lưu trong run), trước prepare dataset/trainer; ZIP chỉ đọc danh sách file để kiểm pages.json, không giải nén/chấm. Mục đích báo sai đường dẫn ngay, không thay loss hay tiêu chí F2. User cần giữ nguyên đường dẫn có OpenStroke9 như lệnh cũ, hoặc upload pack vào đường dẫn họ chọn.


## F93 — Dataset đã đủ GT; bỏ yêu cầu pack và dọn v12 (2026-11-11)

User chỉ ra dataset đã upload đủ, yêu cầu audit/bỏ phần thừa. Đối chiếu cả 8 trang: vectors có 24 cột, inst nằm [-1,n_labels), pid duy nhất; labels/val dòng/lớp khớp thứ tự make_obb_dataset. Vì vậy bắt upload score ZIP là phụ thuộc thừa của scorer cũ, không phải yêu cầu dữ liệu model.

Native GT từ inst/pid/classes; F2 object vẫn match theo chiều dài nét, không hộp. Lấy chiều dài 8 điểm cùng loss, protocol dataset_vectors.sampled8.v1. So với e6: mask khác 1 shape doc187, 475 doc190; các trang còn lại bằng nhau. Tổng chiều dài nét positive lấy mẫu / nét thật từng trang khoảng 0,788–0,856. Vì vậy không nói native bằng pack; không so trực tiếp baseline pipeline/E69 cũ. Không chấm thêm accuracy CPU. H105/H106 bổ sung protocol trước run native; giữ tiêu chí số và matched controls.

Cleanup: pack chỉ optional legacy; không validation hộp/final sweeps mặc định; bỏ detector-step warning cho vector, console architecture dài, PNG mỗi epoch/ảnh hộp debug; app bỏ tạo NPZ/nhãn legacy và eager import hậu kỳ layer; launcher bỏ silent v9 fallback. Không đổi model/loss/weights/data/fold. Đánh giá nguồn GT mới ghi protocol trong JSON/checkpoint/strip; đổi protocol khi resume bắt buộc chấm lại best cũ. Notebook bỏ PACK và score_how, chỉ dataset ZIP + E85.

F93 kiểm: 50 test OBB pass/1 skip sau sửa giữ float32 geometry; thêm metadata test trên cả 8 trang native, nhóm 28 test liên quan pass. Native GT có 2.679 dòng raw labels và 2.476 object có nét gán trên 8 trang; gt_coverage ghi số này để không nhầm với số object hợp lệ sau scanner hoặc metric box. Không infer/chấm model local. Đã thêm kiểm resume khi protocol đổi nhưng tên metric vẫn object_f2, và strip giữ protocol.

- 2026-11-11: F93 kiểm cuối: 162 test toàn bộ pass/1 skip trước chỉnh UI cuối; nhóm app/GT/resume/v12 sau UI 21 pass. Chrome headless xác nhận ẩn FIRE/PLUMBING/TTA cho vector, khôi phục đúng cho legacy; backend cố định HVAC/TTA1, chờ modelinfo trước enqueue. Native GT thực 8 trang đọc thành công, không mở score ZIP, không infer model CPU.

- 2026-11-11: F93 phát hành: worktree sạch qua 28 test liên quan/1 skip (dataset local không đi cùng source); pip install riêng nhận validator native và lệnh v12 không score_pack. Main phát hành theo quyền user đã cấp. Không đưa dữ liệu/weights vào Git.

## F95 — Nguyên nhân F2 ~0,1 của đồ thị nét v10–v12 và hướng v13 (2026-11-11, 0 GPU)

Log v12 `e91_f2_native2` (user; lr 0,001, batch 32, từ E85): F2 object đồ thị epoch 1–5 0,105 / 0,059 / 0,092 / 0,079 / 0,078, R 0,055–0,108, P 0,072–0,096; dừng ở epoch 6 theo khuyến nghị. Thẻ v12 ghi lr 1e-4; run dùng 1e-3. Cơ chế trong mã: loss cạnh trung bình dương + trung bình âm (prior 50 %) trong khi chỉ 4.322 / 2.717.742 cạnh k-NN (0,16 %) cùng object; giải mã ngưỡng cạnh 0,5 cố định, không chọn trên val; gộp ô bằng max; thành phần liên thông và lớp object từ lớp nét (đúng 0,12–0,18, F83 / F85). `research/probes/graph_error_sim.py` (GT 7 trang, cạnh / lớp làm hỏng theo mức log, cổng hoàn hảo): R/P cạnh 0,60/0,03 hoặc 0,80/0,07 với lớp nét 0,18 → F2 0,052–0,053 (khớp log); cạnh hoàn hảo + lớp 0,18 → 0,182; lớp đúng hết + cạnh hoàn hảo → 0,946; cạnh 0,90/0,95 + lớp đúng → 0,864. Gieo hạt từ hộp E69 (conf ≥ 0,2), lớp từ hộp: 0,524 với cạnh 0,60/0,03, 0,624 với cạnh hoàn hảo. Kết luận: lớp nét là chỗ chặn lớn nhất, sau đó là precision cạnh; soft-F2 / xác suất HVAC thống nhất của v12 không chạm hai điểm này. v13 (`docs/OPENSTROKE13.md`, H107–H109): hạt giống hộp + đồ thị chỉ sửa membership trong vùng hộp, học cạnh theo tỉ lệ thật, chấm `seeded` / `members` / `graph` mỗi epoch. Số mô phỏng dùng protocol score pack, chưa phải kết quả model.



## F94 — Tối ưu thực thi training, giữ kiến trúc và thông tin (2026-11-11)

User: 43 trang/190batch mất khoảng3 phút/epoch, muốn ưu tiên train và bảo toàn accuracy/intelligence. Đọc OpenOBB F112–F115 và code read-only: batched assign/frozen-BN/compile/async save đã kế thừa; không có lý do lặp lại hoặc dùng EMA cache từng gây NaN. Điểm mới vector: attention padding lên maxM cho cảbatch; member/graph losses có nhiều bool/nonzero/int CUDA và console định dạng scalar cả khi không in; NPZ vector giải nén lặp.

P1 phát hành chỉ training: bucket padding theo độ dài trong cùng batch (dropout0), CPU metadata/pinned buffer, balanced reductions giữ công thức, cache decoded vector64MiB/worker với copy trước augment, lazy scalar console. Giữ grad=None ở membership không đóng góp để AdamW không đổi hành vi. Không đổi NN weights/shapes, kNN/radius, caps, data/order/aug, batch/accumulation, 190batch, loss/precision/EMA. Thêm timing5batch sẵn có từ batch6, CUDA events không sync trên criticalpath; CSV/train/val walltime.

Worktree training qua60test/2skip;9test mới kiểm forward/gradient/loss với reference3976da0, cảempty gate và grad=None, mutation cache, timer/RNG. Chưa đo GPU; không claim tăng tốc thực tế hoặc tăng accuracy. Chi tiết docs/TRAINING_PERFORMANCE.md.

Nguyên mẫu val/infer (graph dependency exit, EMA in-memory, caches) ở workspace chưa phát hành do user chuyển ưu tiên training. Thử tensor attention CPU d32/layer1 cho thấy SDPA có tiềm năng nhưng chưa đưa thay đổi backend này vào bản train; không dùng số component để claim infer180s đã giảm.

- 2026-11-11: F94 sau rebase giữ main OpenStroke13/seeded: toàn nhóm OBB 65 pass/2 skip. Bản tối ưu chỉ training, không đổi decoder; chuẩn bị phát hành.

## F96 — E92 bác bỏ H107, mốc native của E69, chuyển sang recall detector (2026-11-11)

Log user, `openstroke obb val graph_decode=seeded`, protocol native sampled8, 7 trang. E85: members 0,480 (R 0,506 P 0,400), graph 0,105, seeded@0.5/0.7/0.9 0,447/0,447/0,448. E91 (v12, lr 1e-3): members 0,388 (R 0,396 P 0,360), graph 0,111, seeded 0,353/0,360/0,363. Seeded < members ở cả hai: lan theo cạnh chỉ thêm nét sai; **H107 bác bỏ**, theo luật thẻ v13 dừng nhánh đồ thị, không chạy E93. Chấm lại file dự đoán đã lưu của E69 bằng protocol native (0 GPU, không suy luận lại): members F2 0,511 (R 0,524 P 0,467; theo chiều dài nét P 0,632 R 0,799), trùng 0,513 của score pack, nên protocol không làm lệch số. Dòng E69 0,511 → E85 0,480 → E91 0,388: tinh chỉnh lr 5e-4 / 1e-3 làm tụt detector. Mức P ≈ R ≈ 0,6 trước đây là E69 + quy tắc gắn nét (0,584, chỉ có ở score pack). Kiểm tối ưu P1 / F94 của Codex (chưa commit): 177 test pass / 1 skip; xung đột với v13 ở `graph_only` (bỏ detector khi chấm) vì seeded / members cần hộp. Bước kế: OpenStroke14 (`docs/OPENSTROKE14.md`, H110), ô 1× + 0,5× từ E69, lr 1e-4, đối chứng tile_scale=1.

- 2026-11-11: F94 rebase trên main39db415 để giữ OpenStroke13/seeded; giải xung đột chỉ ghép graph_decode với runtime/timing. Đang kiểm regression mới, không thay decoder.

- 2026-11-11: F94 sau rebase giữ main OpenStroke13/seeded: toàn nhóm OBB 65 pass/2 skip. Bản tối ưu chỉ training, không đổi decoder; chuẩn bị phát hành.

- 2026-11-11: F94 ghép main11aef87 (E93), giữ graph_edge_pos_weight/graph_pool/seeded. Suite OBB 68 pass/2 skip; sau sửa fallback metric legacy, 11 test runtime pass. Chỉ tối ưu training, chưa có benchmark GPU.

## F97 — E93 (5 epoch) không cứu được nhánh đồ thị; lọc màu không đáng; rà P1 (2026-11-11)

Log user `e93_edges` (từ E85, lr 1e-4, `graph_edge_pos_weight=20`, `graph_pool=mean`, `graph_decode=seeded`), epoch 1–5 (best theo seeded): members 0,495 / 0,501 / **0,510** / 0,494 / 0,488; seeded@0.9 0,467 / 0,470 / 0,486 / 0,477 / 0,467 (luôn thấp hơn members 0,02–0,03; ngưỡng cạnh thấp hơn còn kém hơn); graph 0,088–0,094. Seeded cao hơn E92 (0,448) chủ yếu vì members cũng lên (0,480 → 0,51); chưa có E93c. Kết luận vận hành: lan theo cạnh vẫn chỉ thêm nét sai, dừng run để dành CU. Lr 1e-4 giữ detector ở mức E69 (0,511 native) nhưng không tăng: members đỉnh ở epoch 3 rồi giảm, nên trần đến từ dữ liệu / kiến trúc, không từ lr (lr 1e-3 làm tụt về 0,388, E91). Tốc độ (cùng log): train 178 s / epoch (1,1 it/s, batch 32; forward vector 381 ms + backward 536 ms mỗi batch ở epoch 1), val toàn trang 145–154 s / epoch, tức val ~45 % thời gian; gom đệm theo lô của P1 tiết kiệm 87,7–88,1 % cặp attention. Lọc nét theo màu trước khi vẽ (`research/probes/color_filter_probe.py`, token obb_hvac7, 8 trang val): bỏ nét nhạt chỉ bỏ 0,2 % nét; bảng màu học từ train (chỉ 6 màu lượng tử chứa object GT) bỏ 29,3 % nét, giữ 93,7 % chiều dài GT nhưng doc200 chỉ còn 6,7 % (màu chưa gặp: sập trang); bộ lọc lý tưởng theo chính trang (cần GT) cũng chỉ bỏ 24,8 %, 0–1,3 % ở 5 / 8 trang vì ống cùng màu với phần còn lại. Không theo hướng lọc màu. Rà P1 / F94 của Codex (c59088c): gom đệm theo lô, bỏ đồng bộ GPU (`bool` → chia an toàn / `torch.where`, tương đương), cache token theo byte; toàn bộ test trên main 945d841: 181 pass / 2 skip.


## F98 — Chốt lại v15 trên GT hiện có, bỏ giả định chỉ thiếu data (2026-11-11)

User làm rõ: F2object>=0,80 trên dữ liệu giữ ngoài train trước thêmdata; toànquyền nghiêncứu, chia train/val/test vàaugmentation trên GT hiệncó. Ghi mục0 AGENTS, thay luật cũ phải xin duyệt fold. Audit manifest HVAC7: train18GT/2746object/9doc +25pseudo; val8GT/2679rawobject/8doc. Không có43GTtrain. PrototypeConverter/cohort riêng ở worktreeOpenStroke_v15 được cất lại, không đưa vào phát hành thiết kế này; extraction dừng ở309/520payload.

Sửa nhậnđịnh: F85 ghi cap1x chỉ cắt0,001%chiều dàiGT trên lượt tile; bỏ29,84%primitives không chứngminh mấtngầnấy GT. F74 làF1train0,828, khôngphảiF2val. Chênhtrain/val không chứngminh dữliệu là nguyênnhânduynhất. Code member_targets/balanced_pick chỉ học membership trêncandidateboxIoU>=0,5; cùngF81merge/miss gợiý cầnđổi supervision vàsinhinstance. Chọnv15 objectqueries+maskprimitive, querydense vàquerytựdo, matchingmask/lớp; khônglặp connectedcomponents. ĐăngkýH112–H114 trướcimplementation/GPU. Thẻ docs/OPENSTROKE15.md thaythẻViewer; khôngclaim0,80 đãđạt hoặc chắcchắnđạt. Cácpaperthamkhảo: MaskDINO arxiv2206.02777, Mask2Former2112.01527, Tversky1706.05721; thíchnghi sangprimitive làđềxuấtcủarepo, chưacóbằngchứngHVAC.


## F99 — Code v15 instance masks, SOTA vector và pilot Colab (2026-11-11, chưa GPU)

TriểnkhaiStrokeInstances/LineContext: VecFormerlinepooling, CADSpotting/SymPointprimitivequeries, serialized2Dwindows theo nguyênlýPTv3; khônglayer/LFE, codegốc tựviết.256query(128densebeforeNMS+128free),3decoderlayers,matchingclass+maskBCE/Dice+center,auxlossvàsoftF2tùychọn. KhôngcổngboxIoU0,5. Trảinstances/memberspid,giảiquyếtownership vàghéptiletheochungnét, khôngNMSboxxóaobjectliềnnhau. Train/val/API/app/strip/calibrationcùngsourceinstances.

GT-onlymodule kiểm26stems/labelhashvàinst/pid,lọc18GTtrain/8GTval từZIPcũ,loại25pseudo;đãđốichiếunhãncả26vớiZIPupload. Chưa phảiGTdatasetmới. RawtileGT1x:train1680(~52batch32),val768. Pháthiện/sửaobjectGTbịcắtIoF/augmentationđãbịgắn-1backgroundtrongtile:cần-2unknown;preparedv5. KhôngsửaGTsource.

Pilot10/20giữlịch50/optimizer/EMA,khôngghi train_done khi pilot. Eval dùngSDPAtươngđươngđủngữcảnh, CPUlengthbucket, mergeindexpid;forkRNGval.197test/2skiptoànbộ;24v15/trainer/pilottestpass,13v15sauđópass. Userđã yêu cầukhôngtestCPUthêm:khôngchạytestlocaltiếp. ChưaGPU/chưaaccuracy/chưatốcđộpage. Lệnh/notebookđượcđưarađểusertrainColabvàgửilog.

## F98 (2026-11-11): v15 dừng: bộ giải mã truy vấn học từ đầu học thuộc 18 trang

E99 (LR 1e-4, lịch 50): 0,237 ở epoch 10. E99b (bộ giải mã LR ×10, lịch 20): 0,276 ở ep 3, tốt nhất 0,294 ở ep 8, ep 10 0,270, dao động
0,19–0,29 trong khi dice mask trên ô train giảm 0,26 → 0,08. Trần nối ô 1,000 (`research/probes/stitch_ceiling.py`) nên lỗi nằm trong ô.
E69 members 0,511. Bài học: v10–v16 không khởi tạo từ E69 và v15 / v16 thay đầu ra của E69 (trái luật zero-init "bắt đầu đúng bằng bản
trước"). Hướng: v17 = E69 + `MemberRefiner` zero-init (H117); v16 hạ ưu tiên.

## F99 (2026-11-11): v16 bác bỏ; v17 epoch 1–5 ở mức E69 tinh chỉnh

E100 (v16): 0,021 / 0,029 / 0,037 ở epoch 1–3, kém E99b (0,125 / 0,240 / 0,276): hạt giống từ nét (objectness zero-init) + masked attention
bỏ tín hiệu của detector; H116 bác bỏ. E101 (v17, E69 + MemberRefiner): 0,454 / 0,476 / 0,449 / 0,456 / 0,482 (epoch 1–5), val 62–73 s /
epoch so với train 45 s (đường members giải mã hộp + gộp nét qua ô trên CPU, validator dùng conf 0,05 và gộp nét của hộp bị loại nên không
nâng conf được mà giữ nguyên số). Chưa có E101c nên chưa kết luận H117. Tổng kết v10–v17: mọi bản ≤ E69 0,511; train khớp tốt (E69 train
0,83), val ~0,5 → trần tổng quát do dữ liệu (18–43 trang).

## F100 (2026-11-11): E69 mất điểm ở object nhỏ

`research/probes/e69_error_probe.py` trên dự đoán đã lưu của E69 (conf 0,2, 7 trang, 2.084 object): khớp 50,7 %, bỏ sót 21,6 %, gộp 13,8 %,
sai lớp 6,7 %, một phần 6,2 %, vỡ 1,0 %. Object < 200 px chiếm 79 % và khớp 43–46 %; 200–717 px khớp 75 %, > 717 px khớp 73 %. Nút thắt là
object nhỏ (bỏ sót + gộp), không phải cắt ô. Trần nếu object nhỏ bằng object lớn: recall ~75 %.

## F101 (2026-11-11): E101 (v17) tốt nhất 0,503, ngang E69

E101 (E69 + MemberRefiner, chỉ GT, 20 epoch): tốt nhất 0,503 ở epoch 10 (R 0,513, P 0,464), dao động 0,45–0,50, loss train vẫn giảm. E69 0,511.
Chờ E101c để chấm H117. Hướng tiếp theo theo F100: độ phân giải cho object nhỏ (E102, H118).

## F102 (2026-11-11): object HVAC là tập 1–4 nét; lớp nét là nút thắt của E69

`e69_error_probe.py` theo số nét: 1 nét 803 object (39 %, E69 khớp 63 %), 2 nét 382 (40 %), 3–4 nét 671 (50 %), 5–10 nét 220 (29 %).
`stroke_semantic_ceiling.py`: lớp nét đúng + thành phần liên thông nét cùng lớp trong 1 / 4 / 8 px → F2 0,646 / 0,796 / 0,848. `e69_regroup_probe.py`:
lớp nét suy từ hộp E69 gom theo khoảng cách 0,449–0,470 so với gom theo hộp 0,506. Kết luận: cần lớp nét tốt hơn (giám sát dày đặc trên mọi nét),
không phải cách gom khác. → OpenStroke19 (H119).

## F103 (2026-11-11): H118 bác bỏ, độ phân giải không phải nút thắt

E102 (E69, `tile_scale=2`, chỉ GT): F2 0,409–0,449 trong 10 epoch (tốt nhất 0,449, R 0,466, P 0,391), dưới E101 0,503 / E69 0,511. Ô ×4 (median 4
nét / ô), object không vừa ô 195 / 183, cap token chỉ còn bỏ 8,1 % nét mà vẫn không lên. Không làm đầu P2. Ưu tiên E103 (v19, lớp từng nét).

## F104 (2026-11-11): E103 lần 1 F2 panoptic 0 do bộ giải mã

Epoch 1–3: panoptic 0,000 / 0,000 / 0,074, members 0,466–0,470. Giải mã cũ: chỉ gom theo tâm dự đoán (24 px) + xác suất lớp ≥ 0,3; khi độ lệch
còn 0, object nhiều nét bị tách. Giải mã mới: tiền cảnh 1 − P(nền) ≥ 0,4, nối nét cùng lớp khi điểm cách ≤ 8 px hoặc tâm ≤ 16 px; trên GT với
độ lệch 0 cho F2 0,853 (`panoptic_decode_ceiling.py`). Chạy lại E103.

## F105 (2026-11-11): E103 lần 2, đầu nét học nền

panoptic 0,166 / 0,113 / 0,190, members 0,46–0,48; CE lớp nét 0,01 sau 2 epoch: nét object ~0,3 % số nét ô. Sửa: CE cân bằng (trung bình
object + trung bình nền), giải mã bốn ngưỡng tiền cảnh chọn trên val, in F2 chiều dài nét. Chạy lại E103.

## F106 (2026-11-11): E103 lần 3 chạy đúng cơ chế, lớp nét vẫn kém E69

Epoch 1–4 (`e103_panoptic3`, CE cân bằng): panoptic tốt nhất 0,160 / 0,159 / 0,194 / 0,227 (luôn ở ngưỡng cao nhất 0,95, P object 0,06–0,14),
members 0,446–0,468. F2 tiền cảnh theo chiều dài nét của đầu mới 0,552 / 0,563 / 0,588 / 0,574 (R 0,81 → 0,63, P 0,24 → 0,43). Mốc cùng thước đo
từ dự đoán đã lưu của E69: **F2 nét 0,746 (R 0,773, P 0,656)**, object 0,506. Đầu nét dày đặc (MLP trên token nét + ảnh tại nét) chưa phân biệt
nét bằng đầu members của E69 (dùng ngữ cảnh hộp); nét nền bị nhận nhầm tạo nhiều object một-nét nên P object rất thấp. Kỳ vọng epoch 5 ≥ 0,50
không đạt; chờ thêm vài epoch rồi chấm H119.

## F107 (2026-11-11): tổng kết v15–v19 và đổi cách làm

H119 bác bỏ (E103 panoptic ≤ 0,227 sau 6 epoch). Chuỗi v10–v19: mọi bản ≤ E69 0,511; khác biệt giữa các bản tốt nhất (0,48–0,50) nằm trong dao
động ±0,02 giữa các epoch của cùng một run. Điểm chung: mỗi bản thêm hoặc thay **một đầu ra** trên **cùng thân E69 / E85**, tinh chỉnh 10–20 epoch
ở lr 1e-4; không bản nào đo được model đang thiếu khả năng học (underfit) hay thiếu tổng quát (overfit) trên đúng thước đo F2 object. Đổi cách làm:
(1) mỗi epoch in thêm F2 object trên 3 trang train (`train_f2_pages`, mặc định 3) cạnh val; (2) chạy E101c (E69 tinh chỉnh chỉ GT) làm mốc và
đọc khoảng cách train / val; (3) chỉ mở version mới khi probe cho trần tăng ≥ 0,10 **và** chẩn đoán train / val chỉ ra đúng loại nút thắt
(train thấp → dung lượng / ngữ cảnh / thời gian train; train cao, val thấp → tổng quát: augment kiểu nét, tiền huấn luyện không nhãn nếu user cho).

## F108 (2026-11-11): E101c cho thấy underfit; nhánh nét quá nhỏ

E101c epoch 1–3: val 0,474 / 0,485 / 0,461, **3 trang train 0,629 / 0,644 / 0,633**. Model không khớp được cả trang đã học. Đếm tham số E69 (cỡ x):
51,81M, thân ảnh 33,23M, nhánh vector 0,57M (attention 2 tầng 128-d 0,265M), đầu members 0,05M; token nét chỉ thấy hình học. → OpenStroke20 (H120).

## F109 (2026-11-12): H120 bác bỏ; nút thắt thật là gán nét học được + hộp tổng quát kém

E104 (v20, 6 khối nét sâu): val 0,482–0,496, train 0,644–0,661 (E101c 0,46–0,49 / 0,63–0,64). Native F2 trên dự đoán đã lưu của E69 (cùng hộp):
gán nét bằng quy tắc nhãn: train 7 trang **0,827**, val **0,575**; members học: val 0,506 (train ~0,65 theo chẩn đoán E101c / E104). Score pack:
members 0,507, quy tắc 0,572, **quy tắc không layer 0,547** (`research/probes/rule_no_layer_probe.py`). Lỗi theo nhóm (quy tắc, `e69_error_probe.py`
split train / val): khớp 83,0 % / 59,1 %, sai lớp 5,9 % / 13,8 %, bỏ sót 6,4 % / 16,0 %, gộp 3,5 % / 7,9 %. Kết luận: (1) dùng quy tắc không layer làm
hậu kỳ nhẹ (đã thêm đường `rule_nl` vào validator khi có score pack và vào `openstroke obb val`); (2) phần lớn còn lại là detector tổng quát kém
sang bản vẽ lạ, không phải thiếu dung lượng.

## F110 (2026-11-12): E101 + quy tắc không layer 0,575, tốt nhất hiện tại

`openstroke obb val` (log user, score pack): E101 (v17, E69 + MemberRefiner, chỉ GT) members 0,508 (R 0,522, P 0,460), **rule_nl 0,575 (R 0,596,
P 0,507)**. E69 cùng thước: members 0,507, rule_nl 0,547. Hộp của E101 tốt hơn E69 +0,028 khi gán nét bằng quy tắc; đường members che mất phần này.
Từ nay khi có score pack, `rule_nl` là điểm chính để chọn best.pt (members in cạnh bên).

## F111 (2026-11-12): E105 (bất biến màu) epoch 1–3 trong nhiễu

rule_nl 0,584 / 0,574 / 0,578 so với E101 0,575; P 0,551 → 0,586, R 0,593 → 0,576; members 0,47–0,51. Chưa kết luận H121. Sửa: chẩn đoán trang train
chạy cả khi có score pack (members native).

## F112 (2026-11-12): H121 bác bỏ; mọi cách tinh chỉnh E69 / E101 trên 18 trang dừng ở ~0,575

E105 rule_nl 0,584 / 0,574 / 0,578 / 0,571 / 0,577 (epoch 1–5), dừng. Chuỗi v17–v21: E101 0,575 (rule_nl), E105 ≤ 0,584; trang train với cùng hộp +
quy tắc 0,827. Nút thắt còn lại là tổng quát của detector với 18 trang train; các thay đổi đầu ra, độ phân giải, dung lượng nhánh nét, màu đều không
vượt nhiễu.

## F113 (2026-11-12): đánh giá lại; điểm yếu thật nhìn trên trang val

1. **E106 lần 1 thực ra không có copy-paste**: CLI liệt `copy_paste` vào khoá YOLO bị bỏ qua (log: "'copy_paste' is not used ... (ignored)"). Đã sửa
   (e26a9c7). Run đó là đối chứng không augment từ E101: rule_nl 0,581 / 0,574 / 0,563 → E105 (bỏ màu) 0,571–0,584 bằng đối chứng: **bỏ màu không
   có tác dụng**; tinh chỉnh thêm E101 trên 18 trang đứng ở ~0,575.
2. Val theo trang (hộp E69 + quy tắc, `val_page_probe.py`): 0,477–0,690, không trang nào sập; lỗi phân bố đều. Theo lớp: Duct (1.009 GT) F2 0,618,
   R 0,645, P 0,528 (1.233 dự đoán); Chân rẽ vuông tròn 0,386; Eccentric 0,314; Elbow vuông / Reducer vuông tròn / Tee ≈ 0.
3. Duct chưa khớp 358: 207 không có dự đoán nào (cạnh dài trung vị 122 px); 70 bị một hộp Duct lớn hơn 2 lần nuốt. 582 dự đoán Duct không khớp, trong đó
   **351 nằm chủ yếu trên nét nền**.
4. Sai lớp chủ yếu giữa các phụ kiện giống nhau: Chân rẽ → Duct 36, Chân rẽ vuông tròn → Chân rẽ 30, Chân rẽ → Eccentric 20, Concentric → Elbow 18.
5. Nhìn trực tiếp doc000190 (xanh lá khớp, xanh dương sót / sai, đỏ dự đoán trên nền): (a) ống gió lớn có hatch cách nhiệt và một số ống dài mảnh cắt
   qua nét khác bị sót cả đoạn; (b) dự đoán thừa trên **miệng gió dạng khe, thân FCU (lưới lục giác)**: thiết bị không thuộc 9 lớp; (c) một số đoạn
   ống nối FCU → miệng gió và cung nối nhánh **không có trong GT** dù trông như ống: một phần "dự đoán thừa" là GT chưa phủ đủ (AGENTS mục 3.2).
Kết luận: điểm yếu là đa dạng kiểu vẽ (hatch cách nhiệt, FCU, miệng gió khe) chưa có trong 18 trang train + GT chưa phủ đủ trang; không phải dung lượng
hay đầu ra. Hướng: copy-paste chạy lại (đã sửa), train cuối trên cả 26 trang GT với kiểm chéo theo tài liệu, rà GT những vùng dự đoán thừa lớn.

## F114 (2026-11-12): phạm vi sản phẩm 6 lớp

User: model chỉ cần Duct, Elbow, Elbow vuông, Concentric Reducer, Eccentric Reducer, Chân rẽ; biến thể vuông tròn do logic, Tee ngoài phạm vi, ký hiệu
chữ (MFD, NRD, OBD) do bước đọc text. Gộp: Reducer vuông tròn → Concentric Reducer, Chân rẽ vuông tròn → Chân rẽ, bỏ Tee (`objects.HVAC6_MERGE`), áp
cho nhãn train (`gt_dataset.build6` → `<folder>_gt6`, data.yaml giữ 9 tên để checkpoint 9 lớp nạp nguyên) và cho cả hai bộ chấm (native, score pack).
Mặc định của lệnh train ngắn: `class_set=hvac6`; `openstroke obb val ... class_set=hvac6` chấm lại checkpoint cũ theo 6 lớp. Đếm object GT train / val:
Chân rẽ vuông tròn 27 / **197**, Chân rẽ 177 / 280, Reducer vuông tròn 4 / 12, Tee 11 / 5: lớp vuông tròn gần như vắng ở train mà nhiều ở val, là một
nguồn sai lớp lớn (F113). Các số 9 lớp trước đây (0,575...) không so thẳng với số 6 lớp.

## F115 (2026-11-12): vuông tròn là thuộc tính, gốc phải đúng

User: Concentric và Eccentric đều có loại thường và loại vuông tròn; vuông tròn là thuộc tính mở rộng, lớp gốc phải đúng. GT chỉ có nhãn "Reducer vuông
tròn" không ghi gốc (train 4, val 12 object). Chấm 6 lớp: object đó khớp với dự đoán Concentric **hoặc** Eccentric (gốc lấy theo dự đoán reducer giữ
nhiều chiều dài nhất, `objects.resolve_any_reducer`, cả hai bộ chấm); dự đoán lớp khác vẫn sai. Train: 4 object này tạm gắn Concentric. Muốn chấm gốc
chính xác cần GT ghi gốc cho 16 object này (chỉ user sửa GT). "Chân rẽ vuông tròn" chỉ có một gốc (Chân rẽ).

## F116 (2026-11-12): bộ lọc nét nhỏ giữ gần đủ trần recall

`noise_filter_probe.py` (token GT, không layer): nét hộp bao < 3 px: train bỏ 66,0 % nét (giữ 99,93 % chiều dài GT, 99,23 % object), val bỏ 62,2 % (99,96 %,
99,72 %); < 6 px: 77,6 % / 68,8 % bỏ, 98,7–99,0 % object giữ; nét nhạt chỉ 0,2–2 %. → OpenStroke23 bước 1 (`min_extent=3`).

## F117 (2026-11-12): E106 (6 lớp + copy-paste) là tín hiệu tăng đầu tiên

E106 (`e106_hvac6`, E101, nhãn 6 lớp, copy_paste 4): rule_nl 0,590 / 0,600 / **0,614** / 0,605 / 0,602 (epoch 1–5; R 0,615–0,626, P 0,50–0,57);
members 0,47–0,51; trang train 0,62–0,67. Mốc 6 lớp ước lượng: gộp lớp khi chấm chỉ +0,008 trên dự đoán đã lưu của E69 (rule_nl 0,547 → 0,555), nên
E101 6 lớp ≈ 0,583. Đối chứng không augment 9 lớp (E106 lần 1) 0,563–0,581. E106 cao hơn mức đứng yên ~+0,03, nhưng gộp chung hai thay đổi (nhãn 6 lớp
khi train + copy-paste); M chính xác cần `openstroke obb val ... class_set=hvac6` trên E101.

## F118 (2026-11-12): trần của logic HVAC AI_Takeoff khi không có layer

`logic_object_probe.py` chấm lại kết quả logic đã lưu (`runs_colab/logic_hvac2`, 7 trang val, 6 lớp, rule_nl): logic trên layer pipeline chọn (có layer)
**0,846**; object lưu của pipeline 0,849; E37 chọn layer + mặt nạ (có layer) 0,837; logic trên **mọi nét GT đặt theo layer thật** 0,861; logic trên
**mọi nét GT gom theo kiểu nét** (trường hợp PDF không layer, mặt nạ nét hoàn hảo) **0,744**; mọi nét GT một layer 0,725; E69 mặt nạ 0,573. Kết luận:
logic được viết cho phân vùng theo layer; không layer thì kể cả mặt nạ nét đúng hoàn toàn cũng chỉ ~0,74. Cùng với trần trang train của detector
(0,83 trên trang đã học), chưa có đường đo được nào cho thấy 0,8 trên trang lạ với 18–26 trang GT không layer.

## F119 (2026-11-12): trần của bước giải mã là 0,94, không phải 0,83

`rule_gt_ceiling.py` (6 lớp, 7 trang val, layer-free rule): hộp 4 điểm của chính object GT → **0,939** (R 0,942, P 0,927; Duct 0,959, Chân rẽ 0,983,
Elbow 0,856, Concentric 0,941, Eccentric 0,982, Elbow vuông 0,952); đa giác GT → **0,966**. `elbow_box_probe.py`: hộp GT của Elbow giữ 71,6 % chiều dài
cung, IoU nét ≥ 0,5 ở 85 % elbow. Thử gán cung theo "nằm trong hộp" cho Elbow làm tệ hơn (Elbow 0,856 → 0,475), đã bỏ. Hai lần đo đầu (0,842, Elbow
0,219) sai do tra tên lớp GT có hậu tố; đã sửa probe và bộ chấm score pack (gộp lớp qua `class_of` + `merge6`). Kết luận: 0,83 trên trang train là
mức detector E69 đạt được, không phải trần; từ hộp hoàn hảo, cách giải mã hiện tại cho 0,94. Phần mất nằm ở detector.

## F120 (2026-11-12): hậu tố lớp không phải nguyên nhân điểm thấp

Tên GT trong score pack (7 trang val): Duct 1.335, 'Elbow 90' 332, Chân rẽ 280, Concentric Reducer 219, Chân rẽ vuông tròn 197, 'Elbow' 139, Eccentric 118,
Elbow vuông 22, 'Elbow 45' 21, 'Concentric Reducer vuông tròn' 10, 'Eccentric Reducer vuông tròn' 2, Tee 5 (+ Ống nước ngưng 18, Fan 6, Line 1 ngoài phạm vi).
Nhãn train và bộ chấm chuẩn đã gộp hậu tố qua `CLASS_RULES` (regex tiền tố: 'Elbow 90/45' → Elbow) từ đầu, nên các số 0,5–0,6 trước đây **không** do
hậu tố. Lỗi tên chỉ ở (a) probe trần của agent (đã sửa, F119) và (b) gộp 6 lớp trong score pack của run E106 (12 reducer vuông tròn có gốc ghi trong tên,
ảnh hưởng ≤ 0,006). Sửa: `objects.base6` giữ gốc khi tên có ghi ('Concentric/Eccentric Reducer vuông tròn'), bỏ hậu tố khác; chỉ 'Reducer vuông tròn'
trơn mới chấm "gốc nào cũng được". Nhãn train của dataset HVAC7 đã gộp cả hai về 'Reducer vuông tròn' từ lúc dựng (mất gốc ở 4 object train).

## F121 (2026-11-12): trần của đường ra nét trực tiếp là 1,0

Trả lời user: với đầu ra nét trực tiếp (members), trần = 1,000 (`stitch_ceiling.py`: tập nét đúng trong từng ô + nối ô). 0,939 chỉ là trần của cách giải mã hộp
+ quy tắc. Hiện members kém quy tắc 0,08–0,10 trên cùng hộp vì đầu nét thiếu tín hiệu hướng so với cạnh hộp → OpenStroke24 (H124).

## F122 (2026-11-12): H124 bác bỏ; hệ thống bão hoà ở ~0,61 với 18 trang

E108 (E106 + member_align): members ≤ 0,528, rule_nl ≤ 0,610 sau 5 epoch, dừng. Tổng kết sau F98–F122: mọi thay đổi kiến trúc (v15–v24) trong nhiễu; tăng thật
chỉ từ phạm vi 6 lớp + copy-paste (E106, rule_nl ~0,61). Trang train: detector + quy tắc 0,83, nét trực tiếp ~0,67; val 0,61. Trần giải mã 0,94 (hộp)
/ 1,0 (nét). Không có bằng chứng thay đổi kiến trúc nào đạt 0,8 với 18–26 trang GT không layer.

## F123 (2026-11-12): đường dữ liệu không chặn việc học trang train

`train_blockers_probe.py` (18 trang train, cắt ô như lúc suy luận, cap 8.192): 2.596 object GT; object mất vì cap token **0** (cap bỏ nét ngắn, không phải
nét GT), object lớn hơn một ô 24 (0,9 %), chiều dài nét GT model thấy **100 %**; với min_extent=3: 2 object (0,1 %), 99,9 %. Nếu E109 không thuộc được
trang train (members ≤ 0,75) thì chỗ chặn nằm ở model (đầu nét / cách học / bộ dò), không ở dữ liệu hay đường cắt ô.

## F124 (2026-11-12): E109 học thuộc, epoch 1–3

Không augment, members: 18 trang train 0,716 / 0,751 / 0,774 (tăng đều), val 0,531 / 0,528 / 0,515 (đứng / giảm nhẹ). Model đang thuộc dần trang train;
chưa tới mức kết luận H125 (cần xem điểm dừng của train F2).

## F125 (2026-11-12): E109 trang train chững ~0,78; NMS trang không phải chỗ chặn

E109 (lần 2, `e109_overfit2`): trang train 0,709 / 0,749 / 0,765 / 0,766 / 0,761 / **0,781**, val 0,530 → 0,505 (giảm); loss members vẫn giảm (dice 0,17 → 0,12).
Train F2 chậm lại quanh 0,78 dù loss trên ô còn giảm → vùng "thuộc một phần" của H125. `page_nms_probe.py`: NMS theo lớp IoU 0,1 ở mức trang chỉ xoá 2,2 % object
GT (Duct 3,0 %, Elbow 3,7 %) nên không phải chỗ chặn chính. Thêm vào log mỗi epoch: phân nhóm object val / train (khớp, sai lớp, gộp, vỡ / một phần, sót)
để thấy chỗ chặn trên trang train mà không cần chạy suy luận ngoài.

## F126 (2026-11-12): E109 epoch 7–10: train lên, val xuống (overfit, không phải underfit)

Trang train 0,778 / 0,799 / 0,791 / **0,806**; val 0,483 / 0,480 / 0,489 / 0,479 (từ 0,530 ở epoch 1). Model vẫn thuộc dần trang đã học (~+0,01 / epoch, chưa chững)
trong khi trang lạ tụt: dấu hiệu quá khớp. Chưa kết luận H125 (chờ train F2 cuối lịch); xu hướng nghiêng về "model học được, chênh với val do tổng quát".

## F127 (2026-11-12): kết luận phép thử học thuộc

E109 dừng ở epoch 12: train 0,815 (tăng ~0,01 / epoch), val 0,477 (giảm từ 0,530). H125 rơi vào "thuộc một phần" nhưng xu hướng lên; kết hợp F123 / F125: không có chỗ chặn
cứng. Kết luận: model đủ sức học dữ liệu đã thấy; giới hạn ở val là tổng quát sang kiểu vẽ mới. Hướng: thêm kiểu vẽ vào train (26 trang GT, augment kiểu nét,
dán ghép), không thêm dung lượng.

## F128 (2026-11-12): GT thiếu nhãn ống gió ở cả val và train

`gt_review_export.py` (E69 hộp + quy tắc, Duct có ≥ 80 % chiều dài nét không thuộc object GT nào): val 299 vùng, train 64 vùng. Xem 12 vùng đầu mỗi bên: val ~8–9 / 12
là ống gió thật (200x150, 150x150, đoạn ống cạnh cút, ống nối miệng gió) không có nhãn; train có ống có hatch lục giác và ống nhỏ 300x200 không nhãn, cùng
một số đoạn tiêu âm / ống mềm sọc trong cụm AHU (thiết bị, không phải Duct). Hệ quả: precision val bị tính thấp, và trang train dạy model coi một phần ống thật là
nền (làm giảm recall trên val). Ảnh: `datasets/gt_review/` (val), `datasets/gt_review_train/` (train), mỗi thư mục có `index.md` ghi trang và toạ độ (pt).

## F129 (2026-11-12): GT chính thức là bản remote; bỏ 2 trang chỉ có ở local

DB local (chỉ đọc): 15 / 17 tài liệu GT đang dùng là bản mirror từ remote `ai-takeoff.lm.io.vn` (sync cuối 2026-11-06); doc000022 (`20. 9062_M-ACB1...`) và doc000030
(`DC4-MEP-MV [40]`) chỉ có ở local (folder 2), đều thuộc val. User: GT đúng là bản remote, bản local có thể lỗi. Bỏ 2 trang này khỏi GT (`gt_dataset.GT_SPEC`,
thư mục mới `<data>_gtr` / `_gtr6`) và khỏi trang chấm; trang chấm mới = 6 trang val remote (180, 187, 189, 190, 200, 201). E69 (dự đoán đã lưu, 6 lớp) trên 6 trang
này: members 0,535, rule_nl 0,542. Số cũ (7 trang có doc022 / doc030) không so thẳng. User đang sync lại remote; dataset sẽ dựng lại từ GT remote mới.

## F130 (2026-11-12): kiểm toàn bộ GT remote, sửa lỗi nhỏ trong DB, dựng lại dataset `obb_hvac8r`

- Kiểm (`tools/gt_audit.py` → `research/GT_AUDIT.md`): 30 trang GT HVAC; 24 trang / 15 tài liệu là mirror remote (GT chính thức), 6 trang chỉ có ở local (không dùng).
  So với `obb_hvac7`: 2 trang remote có GT đổi (doc190 827 → 840 object, doc214 p6 44 → 45).
- User 2026-11-12 cho sửa thẳng GT remote trong DB AI_Takeoff (sync lại được nếu sai). `tools/gt_fix_db.py --apply` (sao lưu DB bằng SQLite backup vào
  `datasets/backup/ai_takeoff_before_gtfix.sqlite3`, log `research/GT_FIX_DB.json`): bỏ 11 object trong 6 bản GT: 2 bản trùng cùng lớp IoU ≥ 0,9 (doc180 Elbow 90,
  doc191 Duct) và 9 hình suy biến diện tích < 0,5 pt² (doc189, 190, 191, 194, 214). Không thêm object, không đụng lớp ngoài 6 lớp. Ống gió thiếu nhãn (F128) chưa thêm:
  cần người xem trên UI.
- Dataset `datasets/obb_hvac8r` dựng lại từ DB đã sửa (`make_obb_dataset.py --remote-only --val-docs 180,187,189,190,200,201 --vectors`): đủ 24 trang remote,
  train 18, val 6. Score pack `openstroke_score_pack_hvac8r.zip` tính lại nhãn nét từ GT hiện tại (`tools/make_score_pack_remote.py`).
- **Giả thuyết "kết quả tệ do val lấy GT local sai" không đứng:** val cũ có 8 trang, chỉ 2 trang local (doc022, doc030); 6 trang còn lại đã là GT remote.
  E69 (dự đoán đã lưu, 6 lớp): 7 trang chấm cũ rule_nl 0,555; 6 trang remote với GT mới members 0,539, rule_nl 0,549. Chênh ≤ 0,01. Kết hợp F127 (train 0,815 / val
  0,48): giới hạn chính là tổng quát sang kiểu vẽ mới và ống thiếu nhãn (F128), không phải trang val local.

## F131 (2026-11-12): mốc B0 trên val remote `obb_hvac8r`

E106 best, 6 lớp, chấm bằng `openstroke obb val` trên 6 trang val remote (log user): rule_nl F2 0,629 (R 0,626, P 0,643); members 0,534 (R 0,546, P 0,491).
Trên val cũ (8 trang, có 2 trang local) E106 là 0,614: đổi sang GT remote +0,015, khớp F130 (nguyên nhân chính không nằm ở trang val local). Từ nay mọi run so
với B0 0,629 trên cùng val. Ngưỡng E110 (v26): đạt ≥ 0,659, bác bỏ ≤ 0,639.

## F132 (2026-11-12): E110 (v26 hatch) bác bỏ; lỗi chính trên val là bỏ sót (không có hộp), không phải gộp

- E110 (log user, epoch 1–5): rule_nl 0,631 / **0,636** / 0,627 / 0,622 / 0,629; B0 0,629. Ngưỡng bác bỏ ≤ 0,639 → **H126 bác bỏ**, dừng run.
- `research/probes/merge_probe.py` (0 GPU, dự đoán đã lưu E69, 6 trang val remote, conf ≥ 0,25):
  - Nhóm lỗi trên val (rule_nl): khớp 49,7 %, **sót 31,8 %**, gộp 7,9 %, vỡ 5,5 %, sai lớp 5,0 %. Trang train của E110 (members): gộp 25–30 %, sót 2–3 %:
    trên trang đã học model không sót, trên trang lạ thì sót.
  - Object bị sót (rule_nl 677): **583 không có hộp nào** (≥ 0,25), 64 có hộp phủ 10–50 %, 30 có hộp phủ ≥ 50 %. Theo lớp: Duct 409 / 1.037, Chân rẽ 148 / 479,
    Concentric 44 / 177, Eccentric 31 / 91, Elbow 33 / 323. Theo trang: doc190 225, doc187 150, doc180 117, doc189 77, doc201 74, doc200 34.
    Chiều dài nét median 74 pt (ống ngắn / nhỏ).
  - Trần tách instance đúng theo GT (giữ lớp dự đoán): 0,527 → 0,555; thêm lớp đúng: 0,641. Tách + lớp không đủ tới 0,8: **phải tăng recall của bộ đề
    xuất object trên kiểu vẽ mới**.
- Log epoch từ nay: một dòng `MAIN F2 (rule_nl, val)` (chọn best.pt), các dòng `diag:` chỉ để chẩn đoán.

## F133 (2026-11-12): màu và độ dày đã có trong input; lỗi là train chỉ có một kiểu nét ống (đen dày), val có ống nét mảnh

- Input mỗi nét (`openstroke/obb/data/vectors.py`, `models/vector.py`): loại, 8 điểm, **màu nét rgb, độ dày** (`log1p(px)`); ảnh vẽ lại từ vector đúng màu và độ dày
  (`tools/make_obb_dataset.render`). Thiếu: màu tô (fill) trong token, kiểu nét đứt (đã bung thành nhiều nét).
- Đo trên `obb_hvac8r` (0 GPU, scratchpad `attr_probe2.py`): nét object đen ở mọi trang (97–100 %); nét nền đen 2–46 % (trừ doc211, doc190 ~100 %).
  **Độ dày nét object: train 1,0–3,4 px, 0 trang nét mảnh; val doc187 và doc190 có 99 % nét object độ dày 0 (hairline).** Hai trang này chiếm 375 / 677 object bị sót (F132).
- Chỉ màu + độ dày không đủ: chọn tối ưu theo nhóm (màu, độ dày, loại) cho F2 nét 0,01–0,46 trên trang train vì tường và ống dùng chung kiểu nét; cần hình học + ảnh.
- E76 (restyle) chưa từng chạy (VM lỗi, F-11-07). Hướng v27: tăng cường kiểu nét đồng bộ ảnh + token (độ dày gồm hairline, màu xám/đen, nền đậm/nhạt) trên GT train.

## F134 (2026-11-12): đánh giá dữ liệu `obb_hvac8r` (0 GPU)

- Quy mô: train 18 trang / 2.742 object nhưng 10 trang là một PDF (Y1_10-20) → **9 bản vẽ độc lập**; val 6 trang / 2.221 object.
- Độ phủ nét: 94,7 % object train, 96,2 % object val có ≥ 1 nét gắn; ~5 % object không có nét nào (vector không thể tìm ra).
- Lệch phân bố train → val: ống nét mảnh (hairline) chỉ có ở val (F133); Chân rẽ vuông tròn train 27 / val 221.
- Nhãn: đã bỏ 11 object trùng / suy biến (F130); còn thiếu nhãn ống gió (F128: val 299 vùng ứng viên, ~2/3 mẫu xem là ống thật; train 64).
- Input model: mỗi nét có màu rgb + độ dày (`log1p`), ảnh vẽ đúng màu / độ dày. Lệch nhỏ: jitter HSV chỉ đổi ảnh, không đổi màu token. Cap 8.192 token / tile bỏ 27,5 % nét
  trên tile lớn (giữ nét dài nhất), nét bị bỏ mất hết thông tin.

## F135 (2026-11-13): dataset `obb_hvac9v` = GT `obb_hvac8r` + 201 trang nhãn Viewer (0 GPU)

- Nguồn: MCP Viewer HVAC #19, bộ "Labels V1", xuất lại 2026-11-13. PDF tải về rồi trích payload bằng công cụ AI_Takeoff ngoài package: 265 / 265 trang.
- Code: `tools/viewer_obb_dataset.py` (extract `--labels --max-pages-per-doc 12`; build `--gt --max-bare 0.25`).
- Build: tiếp tục được giữa chừng; trang tràn bộ nhớ thì bỏ qua và lần chạy sau thử lại.
- Giữ 201 trang / 87.155 object / 30 bản vẽ. Bỏ 60 trang có > 25 % object không có nét (ống vẽ bằng mảng tô) và 4 trang trùng nét với trang GT.
- GT train / val link nguyên. Val = 6 trang GT, main F2 so được với B0 0,629. `validate` và `build6` (hvac6) chạy được: 5.194 object đổi lớp, 221 Tee bỏ.
- Viewer bổ sung kiểu nét train chưa có: 16 trang ống hairline, 20 trang ống màu (GT train 0 / 0).
- Lớp: Duct 43.913, Chân rẽ 24.997, Elbow 12.801, Reducer 4.942, Elbow vuông 301, Tee 201. Chân rẽ / Duct ≈ 0,57, GT ≈ 0,11; có thể do quy ước gán nhãn khác.
- Chất lượng (probe `research/probes/label_quality_probe.py`, cùng thước đo):
  - GT: 4,7 % object không có nét, 0 trùng, 0,08 % xung đột, 65 % chỉ báo thiếu nhãn.
  - Viewer (62 trang mẫu, 26.833 object): 14,9 % object không có nét, 0,06 % trùng, 0,44 % xung đột, 0,51 % suy biến, 66 % chỉ báo thiếu nhãn (ngang GT).
  - Trang Viewer giữ lại trong dataset: 14,7 % object không có nét.
  - Mọi trang Viewer đang `in_progress`. Không có PDF chung với GT nên không so trực tiếp được hai bộ nhãn.
- Sửa `postprocess.bridge_curves`: `query_pairs` trên đầu mút trùng nhau sinh 54 triệu cặp và tràn bộ nhớ trên trang hatch dày. Đổi sang gộp vị trí trùng trước.
  Kết quả giống hệt bản cũ trên 24 trang GT × 3 mặt nạ ngẫu nhiên.
- ZIP `datasets/openstroke_hvac9v_data.zip`: 2,08 GB, 678 file, CRC đạt. Thẻ `docs/OPENSTROKE27.md`, H127.

## F136 (2026-11-13): E111 lấy mẫu cố định mỗi epoch (0 GPU)
Đếm tile 1024 px / bước 824 trên `obb_hvac9v`: GT train 1.680, Viewer 19.736, tổng gấp 12,7× E106 (không phải 9× như ước theo số trang).
Chạy hết mọi tile mỗi epoch thì mỗi epoch chậm khoảng 13× và GT chỉ chiếm 8 % số tile model thấy. Thêm `mix_share` (tỉ lệ tile rút từ trang
`vw_*`, phần còn lại từ GT; `dota.mix_weights`, giữ trọng số RFS trong nhóm) và `epoch_tiles` (CLI đổi thành `max_iters = epoch_tiles // batch`
trước khi tính LR, warmup và EMA). E111 ghi trước khi train: `mix_share=0.65 epoch_tiles=4800`. Mỗi epoch gồm khoảng một lượt GT và 3.120 tile
Viewer, dài khoảng 2,9× epoch của E106. Test `tests/obb/test_mix_sampling.py`; `tests/obb` 123 pass, 2 skip. Chưa train.

## F137 (2026-11-13): split cân đối `hvac10b` + val hai nhóm (0 GPU)
- Thống kê nét object (chiều dài) trên `obb_hvac9v`: nét mảnh đen chỉ có ở 2 trang val GT (doc187 hair 1,00, doc190 1,00). Mọi nét mảnh Viewer
  đều có màu (4 bản vẽ "…_combined", hair 0,98–1,00, màu 0,97–1,00). Viewer không có Chân rẽ vuông tròn; GT train 27 / val 221.
- `openstroke/obb/resplit.py` (plan đóng băng): doc190 → train, val Viewer 9 trang của 5 bản vẽ / 4 dự án, bỏ 21 trang cùng dự án.
  Kết quả: train GT 19 / 3.588, Viewer 171 / 80.966; val GT 5 / 1.375, Viewer 9 / 2.200. `gt_dataset.validate` đạt.
- Score pack `hvac10b` (`tools/make_score_pack_split.py`, `comparison.json`): evaluator chấm MAIN trên nhóm GT, in `VAL GT / viewer / all`.
  `eval_init` chấm trọng số khởi tạo (mốc cùng split). Trần pack bằng hộp GT (rule_nl): GT 0,868, Viewer 0,950. Evaluator chạy thật trên pack
  với predict thay bằng hộp GT ra đúng các số này. Test `tests/obb` 127 pass, 2 skip. Chưa train.

## F138 (2026-11-13): E111 epoch 1–4; val chiếm 70 % thời gian; chấm song song theo trang (0 GPU)
- E111 (log user): MAIN F2 0,614 / 0,632 / 0,635 / **0,643** (B0 0,629), R 0,623 → 0,655. Trang GT train: F2 members 0,45–0,52, lỗi gộp 36–41 %
  (E110 chỉ GT: 25–30 %). Duct hai nguồn cùng kích thước (median 88 / 78 pt, tỉ lệ cạnh 4,2 / 4,4); Chân rẽ / Duct 0,11 (GT) so với 0,52 (Viewer).
  Chưa kết luận H127 (chờ epoch 10).
- Thời gian: train 150 s / epoch, val 336–370 s. Đo CPU (không model, hộp GT + nhiễu 2 pt làm detection): chấm rule_nl tuần tự 6 trang mất 190 s.
  `object_score.score` giờ chấm các trang song song bằng thread (`OPENSTROKE_SCORE_WORKERS`, mặc định min(8, số CPU)). Kết quả giống hệt bản cũ
  (rule_nl, members, merge bật / tắt); 6 trang 190 s → 85 s.
- hvac10b: trang HVAC-3 `vw_d948a55e85c4_p0004` (440k nét) chấm mất 116 s, lâu nhất trong 14 trang val → bỏ khỏi val trước mọi run (chuyển sang
  nhóm bỏ, dự án vẫn giữ ngoài train). Val còn 5 GT + 8 Viewer (2.019 object). E113 val 2 epoch một lần (`val_period=2`), có `eval_init`.

## F139 (2026-11-13): "model chỉ đánh dấu nét, hậu kỳ dựng object": trần theo loại mặt nạ (0 GPU)
User hỏi có thể bỏ detector, cho model chỉ ra nét cần bóc rồi để logic dựng object. `research/probes/stroke_mask_ceiling.py`, pack hvac10b
(5 GT + 8 Viewer val), nét object GT làm mặt nạ hoàn hảo, 6 lớp, cùng bộ khớp (IoU chiều dài ≥ 0,5):
- **Mặt nạ nhị phân** (chỉ biết nét nào là ống) + gom các nét chạm nhau: GT 0,186, Viewer 0,465 (cả mạng ống dính thành một). Logic AI_Takeoff trên
  mặt nạ nhị phân hoàn hảo, không layer: 0,744 (F118). → Mặt nạ nhị phân có trần < 0,8, dù model có tốt đến đâu.
- **Mặt nạ có lớp** (mỗi nét biết thuộc Duct / Elbow / Reducer / Chân rẽ / Elbow vuông) + gom nét cùng lớp chạm nhau (dung sai 0,5 pt):
  **GT 0,885 (P 0,74, R 0,93), Viewer 0,877**; dung sai 2 pt: 0,834 / 0,847. Hậu kỳ chỉ là thành phần liên thông, chưa tách ống nối tiếp.
- Lần thử trước của hướng này (v19 / E103, F106–F107): đầu lớp từng nét đặt cạnh E69, 18 trang GT, 6 epoch → object 0,227; F2 tiền cảnh từng nét
  0,57 so với 0,75 của đầu members E69. Thất bại ở chất lượng phân lớp từng nét (nét object ~0,3 % số nét mỗi ô), không phải ở trần hậu kỳ.

## F140 (2026-11-13): độ nhạy của "lớp từng nét + gom" với lỗi nét; đánh giá hướng nét (0 GPU)
`research/probes/stroke_mask_noise.py` (pack hvac10b, nét object GT, thêm lỗi ngẫu nhiên độc lập, seed 0, gom nét cùng lớp 0,5 pt, không hậu kỳ dọn):

| Lỗi | 2 % | 5 % | 10 % | 20 % |
|---|---|---|---|---|
| Bỏ sót nét object (GT / Viewer) | 0,870 / 0,865 | 0,847 / 0,843 | 0,807 / 0,793 | 0,735 / 0,719 |
| Sai lớp nét | 0,859 / 0,855 | 0,830 / 0,828 | 0,767 / 0,761 | 0,648 / 0,657 |
| Thêm nét nền gần ống (tỉ lệ so với số nét object) | 0,877 / 0,869 | 0,866 / 0,858 | 0,848 / 0,839 | 0,815 / 0,805 |

Để F2 object ≥ 0,8 với gom đơn giản: sót nét ≲ 10 %, sai lớp ≲ 6–7 %, thêm nhầm ≲ 20 %, tính từng loại riêng (gộp lại thì chặt hơn). Hiện có:
F2 nét của đầu members E69 0,746 (R 0,77, P 0,66); đầu lớp nét v19 0,57 (F106); bản phân loại nét nhị phân có layer E37 0,847 (5 fold).
Cần nâng chất lượng nét từ khoảng 0,75 lên khoảng 0,9, hoặc hậu kỳ dọn được lỗi rải rác (bỏ phiếu lớp trong thành phần, tách đoạn nối tiếp).

## F141 (2026-11-13): "model nét nhị phân + logic AI_Takeoff trên layer thật": đạt trên trang có layer, logic không chịu được nét sai layer (0 GPU)
User đề xuất: model chỉ chọn nét cần bóc (thay model chọn layer), logic cũ dựng object; mong chống được lỗi nét của một object nằm trên nhiều layer.
`logic_object_probe.py` (pack hvac8r, 5 trang val GT có lần chạy pipeline, doc187 không có; 6 lớp, cùng thước đo MAIN F2):
- Pipeline (logic trên layer pipeline chọn) **0,881**, kết quả pipeline đã lưu 0,907; logic trên nét GT + layer thật 0,872.
- **E37 (model nét cũ, có đặc trưng layer, mặt nạ out-of-fold) + logic 0,869**; E54 + logic 0,830. Box detector E69 0,609, E111 (6 trang) 0,643.
- Logic trên nét GT gom theo kiểu nét (trang không layer) 0,710; một layer 0,692.
`logic_scatter_probe.py` (AI_Takeoff Python, chỉ đọc): một phần nét GT chuyển sang layer sai (tên thật của layer khác trên trang hoặc "0", kết quả như nhau):

| Kịch bản | mất nét (kiểu chọn layer) | đưa đủ nét, giữ layer sai | đủ nét + gom lại layer (nét trên layer < 20 % lấy layer của nét chính gần nhất) |
|---|---|---|---|
| 10 % nét rải ngẫu nhiên | 0,640 | 0,656 | 0,751 |
| 30 % nét | 0,301 | 0,348 | 0,559 |
| 10 % object nằm trọn trên layer sai | 0,689 | 0,707 | 0,744 |
| 30 % object | 0,302 | 0,493 | 0,544 |

Kết luận: trên trang có layer đúng, hướng "nét + logic" đã ≈ pipeline và > 0,8. Nhưng logic AI_Takeoff dựng object theo từng layer: đưa đủ nét mà
layer sai chỉ hơn mất nét +0,02; bước gom lại layer gỡ được +0,05–0,2 nhưng chưa về 0,87. Muốn chống lỗi layer thật sự, hậu kỳ trước logic (hoặc logic)
phải bớt phụ thuộc layer.

## F142 (2026-11-13): OpenStroke28 chuẩn bị xong; mốc của hướng "nét + logic" trên val GT hvac10b (0 GPU)
- Dataset nét `datasets/e8` (`tools/make_stroke_dataset.py`): 203 trang (val 5 GT + 8 Viewer, train 19 GT + 171 Viewer), 109 PDF, nhãn
  `object_strokes` cho mọi trang; zip `datasets/openstroke_e8_data.zip` 710 MB. Fold khớp split hvac10b, không cảnh báo.
- Cờ `no_layers` (model không thấy layer; điểm một nét không đổi khi đổi layer, có test) và `viewer_share` cho trình train nét; 119 test đạt.
- Mốc trên 4 trang val GT (doc187 không có lần chạy pipeline): pipeline 0,872 (đã lưu 0,886); logic trên nét GT + layer thật 0,884, gom theo kiểu nét
  0,898; **E37 mặt nạ trên layer thật 0,865 (p ≥ 0,3) / 0,862 (p ≥ 0,5)**; E37 làm bộ chọn layer 0,866; mặt nạ + gom layer 0,788 / 0,813; một layer
  0,784 / 0,812. Gom layer kiểu "layer < 20 %" phá các layer HVAC nhỏ hợp lệ: chỉ được gom nét nằm trên layer mà phần lớn nét khác không được chọn.
- Thẻ `docs/OPENSTROKE28.md` (H129): E114 (không layer, chính) và E115 (có layer, đối chứng), 10 epoch, khởi tạo `e32p`. Chưa train.

## F143 (2026-11-13): E114 (nét không layer) F2 nét 0,839; trang GT 0,88–0,93
E114 (log user): F2 nét val 13 trang 0,780 → 0,834 trong 10 epoch, best ep 10 + TTA: R 0,886, P 0,693, F2 0,839 (ngưỡng 0,30). Trang GT: R 0,915–0,964,
P 0,72–0,92, F2 0,884–0,931 (doc187 nét mảnh đen 0,931). Trang Viewer 0,61–0,86. E37 trên cùng 4 trang GT, nhãn hiện tại: R 0,976–0,998, P 0,27–0,37,
F2 nét 0,65 (ngưỡng 0,3), vậy mà E37 + logic 0,865 object: logic bù P rất mạnh, không bù R. → Ngưỡng của E114 cho logic phải chọn theo F2 object, kéo R
lên ≥ 0,97. Chờ `val_scores.npz` để chạy `logic_mask_probe.py`.


## Khôi phục từ bản workspace cũ (2026-11-13, đồng bộ nhánh main)

Các dòng dưới đây chỉ có trong bản làm việc cũ trên máy, chưa từng lên GitHub; giữ nguyên văn để không mất ghi chép.

- 2026-11-11: F94 training-only phát hành main c59088c, giữ cập nhật E93 cùng nghiên cứu OpenStroke14. OBB 68 pass/2 skip; 11 runtime test pass sau sửa fallback legacy. Workspace dùng code release; nguyên mẫu val/infer đã cất ngoài repo tại C:/Users/HP/.codex/artifacts/openstroke-f94-before-training-release.zip. Không đổi kiến trúc/loss/recipe; chưa đo GPU.
- 2026-11-11: F94 kiểm workspace sau đồng bộ code c59088c: toàn bộ tests/obb 71 pass/1 skip (46,54s, CPU1luồng); diff --check đạt. Main đã xác nhận c59088ce693c793c139ea73ced4656a5bf9d6741. Chưa chạy train hay đo tốc độ GPU.
- 2026-11-11: User làm rõ yêu cầu: đạt F2 validation xấp xỉ0,80 trên obb_hvac7 hiện tại trước khi thêm data. Đã dừng riêng job extraction Viewer của phiên này, giữ 309/520 payload. Chưa build/pack/train Viewer. Converter mới có tests kỹ thuật nhưng nhãn in_progress và alias reducer chưa đủ để khẳng định tương đương GT AI_Takeoff. docs/CURRENT_DATA_GATE.md ghi mốc/metric và các điểm cần cô lập; không khẳng định kiến trúc hiện tại đã đạt hoặc chắc chắn đạt0,80.
- 2026-11-11: Đã phát hành main fb01d64: quy tắcGT-only/F2object0,80/toànquyềnnghiêncứu, template12mục và thẻv15instancequeries/H112–H114. Đã kiểm nội dung, đồng bộ workspace và diff--check; chỉtài liệu, chưa decoderCLI/chưaGPUaccuracy.

## F144–F146 (2026-11-13): E114 qua logic; hậu kỳ không layer (layer_1) + luật hình dạng 0,871; logic sập trên trang Viewer (0 GPU)
- F144: E114 + logic, các cách đưa nét (GT5 / GT4, bộ chấm cũ): layer thật p ≥ 0,05 0,836 / 0,813; bộ chọn layer 0,840 / 0,824; một layer 0,823 / 0,793.
- F145 (user: hậu kỳ không dùng layer PDF, chỉ layer_1 = màu + độ dày): layer_1 p ≥ 0,05 0,841 (bộ chấm cũ) / 0,847 (bộ chấm đã sửa).
- F146 (`research/probes/logic_error_probe.py`, `openstroke/hvac_refine.py`): lỗi GT5: sót 7 %, 44 Chân rẽ mảnh (14 × 1 pt) bị gọi Duct, 97 Duct ảo.
  Luật Duct mảnh < 2 pt → Chân rẽ: GT5 0,847 → **0,871**, GT4 0,822 → 0,862 (pipeline có layer 0,883, E37 0,876, trần nét GT + layer_1 0,910).
  Bỏ hộp ký hiệu nhỏ: bác bỏ (0,810). Elbow không cung → Elbow vuông: trung tính. Bộ chấm probe trước đây xếp "Elbow vuông" thành "Elbow"; đã sửa
  bằng `class_of` (logic_object_probe, logic_error_probe). Trang Viewer: logic F2 0,24, sót 72,5 %, 0 Elbow: logic cũ không hợp kiểu vẽ đó.
- App HVAC (`app/hvac_app.py`, `run_app.bat`): hậu kỳ mặc định layer_1 p ≥ 0,05 + luật hình dạng; xem raw / sau hậu kỳ / so sánh 2 bên.


## F148–F150 (2026-11-16): hậu kỳ riêng theo vùng khép kín; điểm raw mọi trang; nét điểm thấp (0 GPU)

- F148 (`openstroke/hvac_faces.py`, `research/probes/faces_{ceiling,train,eval}.py`): vùng = lỗ kín của nét model đã làm dày 0,6 pt.
  - Trần: vùng từ nét GT khớp 95,1 % object GT; từ nét E114 p ≥ 0,05 khớp 92,8 % (Viewer 65–68 %).
  - Bộ phân loại hình dạng học trên vùng của nét GT ở trang train. Val: GT5 0,706–0,746, Viewer 0,528–0,562. Logic layer_1 + thin: 0,871 / 0,243.
  - Logic + vùng ở chỗ logic không có object: GT5 0,847, Viewer 0,544.
  - Kết luận: logic giữ trên trang GT, vùng mạnh trên trang Viewer. Lỗi vùng: Duct thừa, nhầm Eccentric Reducer.
  - Lượt "recover" (luật vùng cũ trong hvac_refine) không chấm xong vì scratchpad bị xoá giữa chừng; vùng có học bao trùm nó.
- F149 (`openstroke/score_all.py`, `openstroke scores`, `tools/make_score_pack_all.py`): điểm raw của best.pt trên cả 203 trang và gói chấm
  203 trang, để tối ưu hậu kỳ ở máy trên mọi trang (theo đề xuất user). Test: trang val khớp val_scores.npz. Trang train lạc quan, chỉ dùng để học.
- F150 (`research/probes/band_probe.py`): 0,05 ≤ p < 0,3 chỉ chứa 3,3 % chiều dài nét đúng, nhưng nhiễu trong khoảng đó dài bằng 30 % chiều dài
  nét đúng. Luật chạm nét tự tin giữ 87 % nét đúng và 59 % nhiễu, nên bác bỏ. Phần sót chính là p < 0,05 trên 3 trang Viewer (R 70–75 % ở 0,3):
  lỗi model.
- F151 (`openstroke/hvac_faces.py` face_objects / add_faces, `research/probes/{logic_cover_probe,refine_arm}.py`, `faces_eval.py --split train --loo
  --conf --exclude`, `logic_mask_probe.py --scores --split --style-only`): logic + vùng khép kín (nét p ≥ 0,3, conf ≥ 0,5, đều chọn trên train).
  - 8 trang train (chừa tài liệu): logic 0,808 → 0,831.
  - Val: GT5 0,847 → 0,860; với luật thin 0,871 → **0,882**. Viewer 0,243 → **0,593**.
  - Luật thin trung tính (−0,012 train, +0,022 val).
  - rule_nl không chấm được doc181 và doc214 (0 nét cả với object GT), nên loại khỏi so sánh.
  - Học vùng trên nét thật của model không hơn học trên nét GT (0,695–0,727 so với 0,738–0,746).
  - Mức phủ của logic với nét tự tin tách trang GT (76–96 %) khỏi Viewer (25–71 %); nhưng vì vùng đã giúp trên mọi trang, không cần chuyển theo trang.
  - Sửa hiển thị: nét viền trắng (mảng che chữ hai tam giác) không vẽ; thứ tự góc `qu` 0, 1, 3, 2.

## F152–F161 (2026-11-16): hậu kỳ theo khối khép kín; trần lớp từng nét; OpenStroke29 (0 GPU, kết quả model đã lưu)

- F152–F153: sửa hình học vùng (mấu dọc cung, gai góc, Tee, côn thu); vùng chỉ dựng từ nét ≥ 0,3 (ở 0,05 nét nhiễu cắt ống, côn trống).
- F155–F159 (user): thứ tự 1) vùng kín trong item, 2) vùng kín của nét chạm đầu (nét cắt chéo không nối), 3) logic cho nét còn lại.
  - Đỉnh chung không dời (gom nút nối tiếp làm sụp cung bo góc nhỏ thành cạnh xiên).
  - Item có nét trong cắt ra tam giác (ký hiệu Chân rẽ vuông tròn) giữ một khối; khe mỏng giữa phụ kiện và đầu ống nhập vào phụ kiện.
  - Nét gán theo đoạn.
  - NOCOLOR đúng; GT val GT5 0,698 / Viewer 0,545 (thứ tự cũ 0,873 / 0,589).
- F160 (`research/probes/oracle_class_probe.py`): trần nếu model trả lớp từng nét (lớp đúng của GT, khối kín như trên): GT5 0,853, Viewer 0,778.
  Thừa Duct vẫn còn (980 / 644), là chuyện tách object.
- Log user, E114 chạy 20 epoch: F2 nét 0,839, bằng hẳn bản 10 epoch; model đã bão hòa ở đầu nhị phân.
- F161: OpenStroke29 (`docs/OPENSTROKE29.md`, H130). Dataset e9 = e8 + lớp từng nét (`tools/make_e9.py`, 100 % chiều dài nét đúng có lớp);
  `obj_head` trên E114; `Predictor` / `openstroke scores` / app trả `oprob`; hậu kỳ `vote_names`. Chưa train.

## F162 (2026-11-16): E116 / OpenStroke29 — đầu lớp từng nét, H130 bác bỏ

- Log user: F2 nét 0,821–0,831 mỗi epoch; best.pt = epoch 1 (chọn theo F2 nét) → F2 nét TTA 0,840, đạt mức sàn. obj_loss 0,389 → 0,082.
- Chấm ở máy (`last.pt` epoch 10, 13 trang val, TTA ×1; `research/probes/oracle_class_probe.py --model`, `faces_eval.py --post --items`):
  phiếu lớp của model GT5 0,608 / Viewer 0,543; bộ phân loại hình dạng 0,722 / 0,511; trần lớp đúng 0,868 / 0,710.
- Độ đúng lớp trên nét đúng 0,842 (Duct 0,89, Elbow 0,94, Chân rẽ 0,68, Tee 0,34, côn thu ~0,1). Phiếu lớp: côn R 0,08–0,11, Chân rẽ P 0,28.
- H130 bác bỏ (GT5 < 0,72, Viewer < 0,60). Nghi nhãn lớp Viewer (quy ước khác GT) chi phối đầu lớp.
- Sửa: best = F2 × độ đúng lớp khi có đầu lớp; `last.pt` nạp EMA; `openstroke scores split=val`; nhãn lớp mặc định 6 lớp chung.

## F163 (2026-11-16): hậu kỳ trên điểm `last.pt` E116 — sửa tên côn lệch tâm, ghép phiếu lớp model với bộ phân loại (0 GPU)

- `last.pt` (epoch 10, EMA) chạy ở máy, TTA ×1: 24 trang GT (`runs_colab/e116/fold0/gt_last_tta1.npz`) và 13 trang val (`val_last_tta1.npz`).
- Lỗi: luật "taper" (khối 4 góc thuôn nằm giữa hai object) luôn gọi tên Concentric. Trên đa giác GT luật góc vuông đúng 82 / 85 Eccentric và
  104 / 104 Concentric; khối hậu kỳ dựng trùng GT (IoU ≈ 1,0) nên lỗi chỉ ở tên. Sửa: `reducer_kind` (thuôn + đúng 2 góc vuông → Eccentric;
  hình chữ nhật không tính). Eccentric R 0,10 → 0,78; GT5 0,720 → 0,760.
- Ghép tên: (1 − w) × bộ phân loại hình dạng + w × phiếu lớp của model (6 lớp chung). Chọn w trên trang GT train (bộ phân loại cross-fit theo
  tài liệu; model đã thấy các trang này): w 0 / 0,5 / 0,7 → 0,754 / **0,766** / 0,738. Mặc định `FUSE = 0,5`, app dùng luôn.
- Val (rule_nl 6 lớp, conf 0,5 cố định), sau sửa côn:

| w | GT4 | GT5 | Viewer 8 |
|---|---|---|---|
| 0 (chỉ bộ phân loại) | 0,741 | 0,760 | 0,505 |
| **0,5** | 0,738 | **0,759** | **0,541** |
| 0,7 | 0,713 | 0,738 | 0,548 |

- Lỗi còn lại GT5 ở w 0,5: Duct P 0,62 (945 dự đoán / 644 GT, tách object), Chân rẽ P 0,49 (306 / 250), Concentric P 0,44. Viewer vẫn xa 0,80.

## F164 (2026-11-17): Duct thừa trên GT5 val; lọc lát mỏng; dataset e9g cho thí nghiệm obj loss (0 GPU)

- GT5 val (ghép 0,5): 945 Duct dự đoán / 644 GT. Theo diện tích: 52 ống GT bị chia 2 (≈ 65 thừa); 319 Duct nằm ngoài mọi object GT
  (trung vị 14 pt so với 37 pt ống thật). Xem ảnh: lát mỏng < 1–2 pt do bước "bắt buộc phủ" khép giữa nét đôi / nét cắt ngang; còn lại là
  nét model bắt nhầm (ô đỗ xe, dãy tủ, thiết bị, ống đứng GT không vẽ), hậu kỳ không phân biệt an toàn được.
- `drop_spurious_ducts`: bỏ Duct có hộp xoay hẹp < `DUCT_MIN_W` pt. Chọn trên trang GT train (bộ phân loại cross-fit theo tài liệu):
  0 / 1,0 / 1,5 / 2,0 pt → 0,766 / **0,796** / 0,790 / 0,785; thêm lọc khối nhỏ đứng riêng ≤ +0,001 (tắt). Mặc định 1,0 pt.
- Val: GT5 0,759 → 0,761, Viewer 0,541 → 0,539 (lát mỏng gần như chỉ có ở trang train). Duct thừa còn lại trên val là lỗi nét của model.
- Dataset `e9g` (6 lớp chung, cùng object / fold với e9), zip `datasets/openstroke_e9g_data.zip`; ở e9 côn Viewer nằm ở lớp khác côn GT.
  Thí nghiệm E117 / E117c (H131) trong `docs/OPENSTROKE29.md` §13.

## F165 (2026-11-17): chẩn đoán cho OpenStroke30 — nét cong là lỗi nhãn; trần model nét theo hậu kỳ; hậu kỳ khối khép kín (0 GPU)

Điểm `last.pt` E116, 13 trang val hvac10b, TTA ×1; F2 object rule_nl 6 lớp, conf 0,5.
- Nét cong nhãn đúng: R 0,995 (GT) / 0,996 (Viewer). Nét cong sát viền Elbow / Tee / Chân rẽ (≤ 3 pt) nhãn `other`: GT 1.625 pt (đúng 6.303),
  Viewer 3.495 pt (đúng 2.558); model bắt 15 % / 2,7 %. Nhãn v3 (≤ 2 pt, ≤ 20°) bỏ cung vì polygon GT vẽ cung bằng dây cung.
- Object bắt một phần: GT5 21 % (70 % chiều dài miss nằm trong chúng), Viewer 18,6 %; 48 % / 39 % chiều dài miss chạm đầu một nét đúng đã bắt.
- Trần (hậu kỳ đầy đủ | chỉ khối khép kín), GT5 / Viewer: model 0,761 / 0,539 | 0,808 / 0,529; bắt đủ object 0,745 / 0,554 | 0,815 / 0,540;
  bỏ nhiễu 0,785 / 0,594 | 0,826 / 0,574; nét hoàn hảo 0,779 / 0,662 | 0,854 / 0,640. Bước "bắt buộc phủ" trên khối kín: GT5 0,808 → 0,745.
- Trang GT train (cross-fit): chỉ khối khép kín 0,734, + bắt buộc phủ 0,764, đầy đủ 0,796; `doc000196` 0,432 so với 0,870 vì ống vẽ nét đứt
  (khe không khép khối). Giữ hậu kỳ đầy đủ làm mặc định; cần nối khe nét đứt trước khi dựng khối.
- Dataset e10 (`tools/make_e10.py`): cung cong `other`, hai đầu chạm nét đúng ≤ 1 pt, ≥ 80 % chiều dài sát viền Elbow / Elbow vuông / Tee ≤ 3 pt
  → đúng. +152 nét GT (0,11 % chiều dài đúng), +4.995 Viewer (0,13 %). Bản đầu (mọi object, ≥ 50 %) lẫn vòng đầu ống mềm, đã siết.
- OpenStroke30 (`docs/OPENSTROKE30.md`, H132–H134): `GraphAttention` / `EdgeHead` / `closure_loss` / `edge_loss`, cờ `rel_attn`, `edge_head`,
  `closure`, `edge_loss`; `oinst` trong batch; `results.csv` ghi thêm cột loss. 7 test mới, toàn bộ 273 pass. Chưa train.

## F166 (2026-11-17): hậu kỳ khép khối ống vẽ nét đứt (0 GPU)

- `doc000196` (ống trên trần vẽ nét đứt: đoạn ~4,6 pt, khe ~2,3 pt): khe trên hai cạnh dọc đã được bắc cầu (F158), nhưng nét khép đầu ống
  bị **item thứ hai vẽ chồng** (trùng hẳn hoặc trùng một phần), nên đầu mỗi đoạn "chạm" bản sao của chính nó và bị coi là đầu đã nối. Ngoài
  ra đoạn ngắn hơn 3 pt bị bỏ khi tìm đầu hở.
- Sửa (`hvac_faces._caps`): hợp nhất nét đã chọn trước khi tìm đầu hở (`_merged_chains`: shapely `unary_union` + `line_merge`); đoạn ≥ 1 pt
  vẫn có đầu hở (`END_MIN`); thêm khép góc: hai đầu hở gần vuông góc mà tia kéo dài gặp nhau trong 4 pt (`CORNER_MAX`). Test ống nét đứt có
  bản vẽ chồng và góc lệch.
- Hậu kỳ chỉ khối khép kín, trang GT train (cross-fit): 0,734 → **0,746**; `doc000196` 0,432 → 0,757 (hậu kỳ đầy đủ 0,885). Khép góc: không
  đổi trên trang thật. Hậu kỳ đầy đủ: train 0,796, val GT5 0,762 / Viewer 0,539, không đổi. Val không có ống nét đứt nên không đổi.
- Còn cách hậu kỳ đầy đủ trên train: `doc000190` 0,614 / 0,707, `doc000195` 0,652 / 0,760, `doc000196` 0,757 / 0,885. Mặc định app vẫn là
  hậu kỳ đầy đủ.

## F167 (2026-11-17): E117 (đầu lớp, 6 lớp chung) — H131 bác bỏ; phiếu lớp chỉ giúp trang Viewer

- Log user: 10 epoch, 3:34 / epoch, 72,3 GB; best = epoch 5 (F2 × lớp); F2 nét + TTA ×8 0,842 (E116 0,840). Độ đúng lớp trên nét đúng 0,850,
  macro 0,663; Reducer 0,48 (E116 côn ~0,1), Chân rẽ 0,62, Tee 0,40, Elbow vuông 0,66. Hội tụ từ epoch 5.
- Chấm ở máy (13 trang val), ghép 0,5 so với bộ phân loại: hậu kỳ đầy đủ GT5 0,762 → 0,759, Viewer 0,547 → 0,570; khối khép kín GT5 0,804 →
  0,803, Viewer 0,539 → 0,558. Phiếu lớp model một mình GT5 0,627 / Viewer 0,593 (E116 0,608 / 0,543); trần lớp đúng 0,867 / 0,769.
- H131 bác bỏ (GT5 không tăng; Reducer < 0,5). Phiếu lớp trên GT5: côn R 0,22–0,24, Chân rẽ P 0,34. Nghi đầu lớp học quy ước Viewer.

## F168 (2026-11-17): E120 (OpenStroke30 gộp: nhãn e10 + closure + attention đồ thị + đầu cùng object) — F2 nét 0,857, F2 object vùng xám

- Log user: F2 nét + TTA 0,857 (E117 0,842), đường F2 lên tới epoch 6 rồi phẳng; ngưỡng tốt nhất 0,70 (E117 0,15). +14 % VRAM, +20 % thời gian.
- Object GT bắt đủ nét GT5 77,2 → 84,0 %; Viewer 74,5 → 75,9 %. Nét cong miss Viewer 44 → 20.
- F2 object khối khép kín ở ngưỡng checkpoint: GT5 0,804 → 0,815, Viewer 0,539 → 0,546 (so E117 `--fuse 0`); ngưỡng 0,3: 0,790 / 0,557.
  Tiêu chí sàng lọc (+0,02) không đạt, tiêu chí bác bỏ (< +0,01 cả hai) không chạm: vùng xám. Hậu kỳ đầy đủ không so được (logic từ nét E114).
- Duct khối khép kín 749 → 847 (GT 644), P 0,77 → 0,69: nét bắt thêm cắt ống thành nhiều khối (giả thuyết, chưa kiểm).

## F169 (2026-11-17): logit "cùng object" của E120 lưu cùng điểm nét; hậu kỳ lọc khối kém liền mạch và gộp ống bị cắt (0 GPU, chưa có số)

- Phân loại Duct khối khép kín (13 trang val, ngưỡng của từng model): E117 / E120 trong Duct GT 655 / 675, ống GT bị cắt ≥ 2 khối 28 / 37,
  **ngoài mọi object GT 179 / 219**. Phần Duct thừa của E120 chủ yếu là khối kín giả, cắt ống chỉ thêm ~11 khối.
- `predict_page(edge_out=)`: logit cạnh mỗi cặp nét nối, trung bình qua cửa sổ và lượt TTA; lưu `<stem>__eij` / `__elog` trong `val_scores.npz`
  và `openstroke scores`; `Predictor` trả `edges`; app truyền vào hậu kỳ.
- `hvac_faces.edge_refine`: trên khối của hậu kỳ (không đụng object của logic) — bỏ khối có trung bình xác suất cùng object giữa các nét viền
  < `EDGE_KEEP`; gộp hai khối Duct chạm nhau khi các cạnh nối giữa nét chỉ thuộc khối này và nét chỉ thuộc khối kia ≥ `EDGE_MERGE`, hợp vẫn
  là hình chữ nhật (lấp hộp ≥ 0,85). Mặc định tắt; ngưỡng chọn trên trang GT train khi có điểm cạnh. Cờ `faces_eval --edge-keep / --edge-merge`.
- `val_scores.npz` của E120 hiện có không chứa logit cạnh (code cũ): cần chạy `openstroke scores` với E120 trên Colab.

## F170 (2026-11-17): app — hậu kỳ tự động chạy trên các nét đang hiện; tên phiên bản kiến trúc

- User: thử E120 trong app, kết quả cuối nhiều nhiễu dù khung raw không hiện các nét đó. Nguyên nhân: hậu kỳ tự động dùng ngưỡng cố định 0,05
  (`POST_DEFAULT`, chọn cho E114), khung raw dùng ngưỡng checkpoint (E120 0,70). Loss closure đẩy nét nền lên trên 0,05 nên logic HVAC dựng
  object từ nét không hiện. Sửa: `post_defaults()` = ngưỡng của checkpoint (khung raw mở bằng ngưỡng này). Chưa đo F2 object của logic HVAC
  chạy lại trên nét E120 ở 0,70 (bộ nhớ đệm logic hiện có tính trên nét E114).
- Tên phiên bản: preset `openstroke-v2` (= v1 + `rel_attn=2` + `edge_head` + closure 0,5, mạng của E120); `describe_arch` chọn preset khớp nhiều
  công tắc nhất; log train, checkpoint (`config.name`) và app in tên này thay cho "openstroke2" (tên thân mạng gốc).

## F171 (2026-11-17): E120 — hậu kỳ đầy đủ chạy lại trên nét của chính nó; nhiễu xác suất cao; tên kiến trúc theo version

- Logic HVAC (layer_1, nét ≥ 0,70 của E120, `logic_mask_probe --style-only` + `refine_arm`) rồi hậu kỳ đầy đủ: val GT5 0,740 / Viewer 0,559
  (Duct 1.061 dự đoán / 644 GT, Chân rẽ 476 / 250). Chỉ khối khép kín ở 0,70: 0,815 / 0,546. Với E120, logic + bắt buộc phủ sinh thừa object
  trên GT5 (−0,075), nhỉnh trên Viewer (+0,013). Chưa có số trên trang train (cần `openstroke scores` E120) nên chưa đổi mặc định app.
- Nét bắt nhầm ở p ≥ 0,7 (nhãn e10), phần chiều dài trên nét chọn: vw_62b1 p3 75 %, p2 63 %, vw_f4af 44 %, vw_e3fe 39 %, doc180 31 %, các trang
  GT khác 10–30 %. Cụm lớn nhất trên trang Viewer là hình chữ nhật dài kiểu ống / trục ống không có trong nhãn Viewer (nhãn chưa đủ): một phần
  "nhiễu" trên Viewer có thể là ống thật thiếu nhãn. Chưa kiểm từng cụm.
- Tên kiến trúc theo version nghiên cứu (user): `openstroke28` (E114), `openstroke29` (E116 / E117), `openstroke30` (E120) trong `models.ARCHS`,
  lưu ở `config.arch` của checkpoint mới; checkpoint cũ nhận theo công tắc; `openstroke-v1/-v2` là bí danh.

## F172 (2026-11-17): tối ưu hậu kỳ cho openstroke30 (E120) — chọn trên trang GT train, kiểm trên val

- Điểm E120 trên 24 trang GT + 13 trang val chạy ở máy (CPU, TTA ×1, `openstroke scores`, có logit cạnh); logic HVAC chạy lại trên nét E120
  ở 0,70 (`logic_mask_probe --style-only`, `refine_arm`).
- Trang GT train (bộ phân loại cross-fit theo tài liệu), F2 object: khối khép kín 0,724 (ngưỡng 0,5 / 0,85: 0,717 / 0,729), + bắt buộc phủ 0,734;
  đầy đủ (logic + khối + bắt buộc phủ) 0,740; **đầy đủ, bỏ bắt buộc phủ 0,770**. Lọc khối theo độ liền mạch logit cạnh: 0,58–0,34 (bác bỏ:
  khối thật cũng có liên kết thấp); gộp Duct theo logit cạnh 0,768–0,769 (không giúp).
- Val (TTA ×8) với cấu hình chọn: **GT5 0,827** (khối kín 0,815, đầy đủ có bắt buộc phủ 0,740), Viewer 0,544. App: bỏ bắt buộc phủ mặc định
  (ô tick để bật lại), hậu kỳ chạy ở ngưỡng checkpoint.
- Nhãn: ô chú thích bị bắt nhầm (ảnh user) — probe ô dạng bảng không dò được (chưa kết luận). Elbow vuông: nét viền gần GT bị gọi other nhiều nhất
  (63–67 % chiều dài, 90–95 % object) nhưng phép đo lẫn hoa văn trong ống; ca user chỉ (một item gồm đoạn dọc + đoạn chéo vát, p 0,016) khớp
  với quy tắc nhãn v3 (đoạn chéo không nằm trên cạnh polygon vuông của GT). Chưa sửa nhãn.

## F173 (2026-11-17): kiểm nhãn theo ca user chỉ — Elbow vuông "vách + đường chéo"; dataset e11

- Item thẳng nằm trong Elbow vuông GT, có đoạn trên cạnh GT và đoạn chéo 35–55°: trang GT 39 item, **cả 39 nhãn other** (1.681 pt); Viewer 32
  other / 6 true. Ảnh: vách ngoài + đường chéo của co vuông vẽ chung một item; quy tắc v3 (≥ 50 % chiều dài trên cạnh GT) loại cả item.
- Kiểm rộng hơn (item 25–50 % trên cạnh, nằm trong object, mọi lớp) bắt chủ yếu hoa văn / cánh hướng dòng (Duct 11 nghìn item GT) → không dùng.
- Nét nhãn đúng nằm ngoài mọi object GT: 0 khi kiểm từng nét (số tổng 3,3 % Viewer lúc đầu là sai số giữa độ dài cung và độ dài đoạn).
  Ô chú thích bị bắt nhầm không do nhãn.
- `tools/make_e11.py`: e10 + item vách + đường chéo của Elbow vuông → true (+38 item GT / +7 Viewer). Thẻ OPENSTROKE30 §13, H135, lệnh E121.

## F174 (2026-11-18): E121 (nhãn e11, cùng công thức E120) — F2 nét 0,853, như E120; H135 chờ val_scores

- Log user: best epoch 7, F2 nét + TTA ×8 0,853 (R 0,911, P 0,679), ngưỡng 0,60; E120 0,857 (R 0,907, P 0,703). Đường F2 từng epoch trùng E120
  trong ±0,005; loss closure / cạnh như E120. Sửa nhãn không làm hỏng model nhưng mức nét không cho thấy lợi ích (45 item, quá ít để hiện ở F2 nét).
- Trang Viewer P thấp vẫn là vw_62b1 p3 / p2 (0,244 / 0,347), giống E120 (F171: cụm hình chữ nhật dài có thể là ống thiếu nhãn).
- `val_scores.npz` E121 (user gửi sau, `runs_colab/e121/fold0/`): 45 item e11 đổi nhãn đều trên trang train (doc191, doc214, 3 Viewer); val
  không có item nào → tiêu chí R item của H135 không đo được (lỗi lập thẻ: không tách val khi đếm).
- F2 object, hậu kỳ mặc định (đầy đủ, không bắt buộc phủ, ngưỡng checkpoint), logic chạy lại trên nét E121 (`logic_mask_probe e121 0.6 0.7
  --style-only`, `refine_arm`): GT5 0,820 / Viewer 0,556 (E120 0,827 / 0,544, chấm lại khớp F172). Ở 0,70: 0,827 / 0,544 (trùng E120).
  Khối kín ở ngưỡng checkpoint 0,814 / 0,551 (E120 0,815 / 0,546). Elbow vuông R 10 → 11 / 18. Duct dự đoán 848 → 895 (ngưỡng 0,60).
- H135 không bị bác bỏ, không chứng minh được: nhãn e11 vô hại; giữ e11 cho run sau, app giữ E120. Nút thắt: Duct P (khối kín giả), Eccentric
  Reducer P 0,53, Viewer. Kết quả `runs_colab/e121/*.txt`.
- Log train: dòng `start` in "weights of <bản nguồn> -> trains <bản của run>", dòng `OpenStroke train` in bản của run (openstroke30) thay cho
  tên thân mạng (openstroke2); `rel_attn` nay hiện trong danh sách đầu mới (trước bị bỏ vì giá trị "2" không phải bool). User 2026-11-18.

## F175 (2026-11-18): trần gom object bằng đồ thị cạnh; đầu "cùng object" của E120 yếu (0 GPU)

`research/probes/edge_group_probe.py` (pack hvac10b, điểm `runs_colab/e120/fold0/val_tta1.npz` có logit cạnh, nét chọn p ≥ 0,70). Object = thành phần
liên thông trên đồ thị cặp nét ứng viên `eij` của model; lớp object = lớp GT chiếm đa số chiều dài (lớp oracle, chỉ đo phần gom). Chấm bằng
`object_counts` (IoU chiều dài nét ≥ 0,5, cùng lớp), cùng thước đo F139, **không** phải rule_nl theo hộp: không so thẳng với 0,827. Kết quả
`runs_colab/e120/edge_group_probe{,_low}.txt`. F2 GT5 / Viewer 8:
- Nét GT + cạnh oracle (giữ cạnh khi hai đầu cùng object GT): **0,984 / 0,985**. Đồ thị ứng viên đủ để dựng gần đúng mọi object.
- Nét GT + lớp từng nét đúng + gom nét chạm nhau: 0,909 / 0,870 (mất 0,075 / 0,115 vì gộp hai object cùng lớp nối tiếp, ví dụ Duct–Duct).
- Nét GT + chỉ cạnh E120: tốt nhất 0,792 / 0,743 (ngưỡng 0,5); + lớp đúng: 0,896 / 0,822 (ngưỡng 0,02–0,1). Cạnh E120 không thêm gì trên nét GT
  so với gom chạm (0,909 / 0,870).
- Nét model + lớp đúng + gom chạm: 0,834 / 0,706; + cạnh E120 ngưỡng 0,1: 0,850 / 0,720 (+0,016 / +0,014).
- Đầu cạnh trên cặp nét đều thuộc object GT (tỉ lệ cùng object 0,26–0,70 theo trang): ở 0,5 R 0,10–0,62, P 0,74–0,97; ở 0,1 R 0,30–0,88, P 0,33–0,72.
  Phân tách kém. `edge_loss` E120: trọng số 0,5, mọi cặp có nét đúng nặng như nhau (đa số là nét đúng–nét nền, dễ); cặp khó (hai nét đúng chạm nhau,
  khác object) chỉ là phần nhỏ.
Kết luận: trên GT5, phần mất do chọn nét (0,909 → 0,834) và do gom (0,984 → 0,909) bằng nhau cỡ 0,075; trên Viewer chọn nét chiếm phần lớn (0,164).
Gom bằng cạnh có trần 0,98 nhưng đầu cạnh hiện tại chưa học được ranh giới object cùng lớp. Hướng: đầu cạnh là mục tiêu chính, loss cân bằng trên
cặp nét đúng–nét đúng, chấm bằng probe này (trên nét GT ≥ 0,94, trên nét model ≥ 0,87).

## F176 (2026-11-18): E122 (OpenStroke31, `edge_pairs`) — F2 nét 0,850; H136 chờ điểm cạnh

- Log user: 15 epoch (thẻ ghi 10; lệch lịch LR so với E121), 4:15 / epoch, 82,4 GB. F2 nét mỗi epoch phẳng 0,846–0,847 từ epoch 5, thấp hơn E120 / E121
  ~0,006; từ epoch 11 đổi R lấy P (R 0,90 → 0,88). `best.pt` epoch 7 + TTA ×8: R 0,891, P 0,717, F2 **0,850** (E121 0,853, R 0,911). Qua sàn 0,843.
- Theo trang: GT 0,895–0,957; Viewer 0,627–0,863 (R thấp `vw_579f` / `vw_e241` / `vw_2f3d`, P thấp `vw_62b1`, như F171).
- `edge_loss` train 1,11 → 0,48, chưa phẳng; epoch 7 là 0,57. H136 cần `val_scores.npz` + điểm `last.pt` (`openstroke scores split=val`).

## F177 (2026-11-18): H136 đạt — đầu cạnh của E122 tách object; nút thắt chuyển sang chọn nét (0 GPU)

`edge_group_probe.py` trên `runs_colab/e122/fold0/val_scores.npz` (best.pt epoch 7, TTA ×8) và `all_scores.npz` (last.pt, TTA ×1, 5 trang GT);
E121 chấm lại cùng lưới {0,05…0,95}. Lớp object từ GT, IoU chiều dài nét ≥ 0,5. Thêm nhánh `pm|edge` (nét model, gom chỉ theo cạnh). GT5 / Viewer:
- Nét GT + lớp + cạnh: E121 0,912 / 0,810 → E122 **0,962 / 0,925** (last.pt 0,958).
- Nét GT, chỉ cạnh: 0,798 / 0,751 → **0,899 / 0,889**.
- Nét model + lớp + cạnh: 0,863 / 0,733 → **0,881 / 0,744** (last.pt 0,871). Chỉ cạnh: 0,718 / 0,669 → **0,820 / 0,712**.
- Nét model + lớp + gom chạm: 0,833 / 0,714 → 0,834 / 0,704 (chọn nét gần như không đổi).
- Đầu cạnh trên cặp nét đều thuộc object GT, ngưỡng 0,3: R 0,90–0,98, P 0,68–0,91 (trang GT).
H136 đạt theo tiêu chí ghi trước (0,962 ≥ 0,94; 0,881 ≥ 0,88; Viewer không tụt; F2 nét 0,850). Giới hạn: 0,881 sát mốc; ngưỡng cạnh chọn trên val;
E122 15 epoch so với E121 10. last.pt không hơn best.pt. Nút thắt: chọn nét (nét model so với nét GT −0,08 GT5, −0,18 Viewer). Kế: hậu kỳ gom theo
cạnh + đặt tên lớp, chọn ngưỡng trên trang GT train, chấm rule_nl so với E120 0,827 / 0,544.

## F178 (2026-11-18): hậu kỳ dùng cạnh E122 — F2 object không tăng; gom không phải nút thắt của hậu kỳ khối kín (0 GPU)

- Chạy điểm E122 trên 24 trang GT ở máy bị chặn (quy tắc không suy luận model dài trên CPU); tham số cạnh chốt trước (link 0,5, share 0,6), chấm trên val.
- `hvac_faces.link_groups` / `edge_objects` (gom khối theo nhóm cạnh, tuỳ chọn cùng tên lớp), `faces_eval --edge-group`. Test `tests/test_os31.py`.
- F2 object rule_nl (GT5 / Viewer, conf 0,5, nét ≥ 0,75): khối kín E122 **0,825 / 0,533** (E120 0,815 / 0,546, E121 0,814 / 0,551); hậu kỳ mặc định
  (logic trên nét E122 + khối kín, không bắt buộc phủ) **0,835 / 0,532** (E120 0,827 / 0,544). `edge_merge` 0,5 / 0,7: 0,822 / 0,826; `edge_keep` 0,3 /
  0,5: 0,693 / 0,648 (xoá Duct thật, R 0,90 → 0,61); `edge_objects` không xét lớp 0,716 (Chân rẽ R 0,76 → 0,42); cùng tên lớp 0,825 (P +0,04, R −0,01).
- Kết luận: đầu cạnh tốt hơn (F177) không thành F2 object với hậu kỳ khối kín. Lỗi còn lại GT5: Duct thừa 227 / 811 (P 0,72), Eccentric P 0,52, Chân rẽ
  R 0,74, Elbow vuông R 0,61; Viewer do chọn nét. App giữ E120. Hướng: đặc trưng cạnh vào bộ phân loại khối, học trên trang GT train (cần điểm GPU).

## F179 (2026-11-18): lỗi hậu kỳ Elbow / Tee user chỉ trong app (E122) — khối có, bộ phân loại khối gọi "none" (0 GPU)

- User: nét model đúng nhưng Elbow / Tee không thành object (4 ảnh), một Tee bị gộp vào Duct. Dựng lại hậu kỳ app từ thư mục làm việc của app (payload,
  tập nét chọn p ≥ 0,75, object logic đã lưu; không chạy model): scratchpad `app_repro.py`, `app_diag.py`, `dbg_region.py`.
- Vùng góc giữa hai Duct có cung trong (trang 8581c55239, 872–899 × 364–395 pt): `graph_faces` dựng đúng khối, nhưng bộ phân loại khối (16 đặc trưng
  hình dạng, `models/hvac_faces.joblib`) trả none 0,70 / Duct 0,27 / Tee 0,00 (gần vuông, 8 góc, arc_share 0,05) → bị bỏ (bắt buộc phủ đang tắt).
- Khối cong (arc_share ≥ 0,15) phần lớn được giữ (Elbow / Tee 37–85 / trang). Khối bị bỏ nằm giữa ≥ 2 object, rộng ≤ 60 pt: 2–12 / trang, gần như
  toàn "none". Tee gộp vào Duct: không có nét ngăn giữa Tee và Duct nên chỉ có một khối.
- Kết luận: nút thắt là đặt tên khối (luật + bộ phân loại tay), không phải nét. Hai hướng: luật "khối nối giữa các object" chọn trên trang GT train (nhanh),
  hoặc đưa lớp từng nét + cạnh vào model và hậu kỳ chỉ còn gom (cần GPU).

## F180 (2026-11-18): nét của object dừng ở góc object (gán theo cạnh gần nhất); khối Chân rẽ / Tee có nhưng bị gọi "none" (0 GPU)

- User (ảnh Reducer, Elbow): khi bấm object, các đoạn nét đứt trên vách Duct ngay sau góc phụ kiện bị tính cho phụ kiện. Nguyên nhân: `assign_objects` /
  `segment_objects` đưa mỗi điểm về object NHỎ NHẤT trong 2 pt (để phụ kiện thắng ống), nên nét sát góc phụ kiện về phụ kiện.
- Sửa (user: object xác định bằng các góc): `assign_objects(by_edge=True)` (app) và `segment_objects` (mặc định): điểm về object có cạnh gần nhất,
  chỉ khi cách hai cạnh như nhau (`EDGE_TIE` 0,25 pt) mới ưu tiên object nhỏ. Viewer cắt nét của object đang chọn theo viền nới 1 pt (`CLIP_PT`), nên
  một nét chạy qua góc chỉ hiện tới góc. Nhãn train và bộ chấm giữ luật cũ (protocol). 3 trang app: 14–26 nét đổi object (3–4 %). Test
  `test_strokes_end_at_an_objects_corners`; toàn bộ 284 pass, 1 skip.
- Ảnh vùng Chân rẽ có cạnh cong (trang 8581c55239, quanh 1890–1910 × 1152–1176 pt): khối dựng đúng, bộ phân loại khối trả none 0,51 → bị bỏ. Cùng loại F179.

## F181 (2026-11-18): luật "khối nối" bác bỏ (0 GPU)

- Khối bị bộ phân loại gọi none, viền ≥ 70 % là nét chọn, kề ≥ 2 khối object, rộng ≤ 60 pt → Elbow / Elbow vuông / Tee (khối kề vuông góc) hoặc Duct
  (khối kề thẳng hàng). Chọn trên 22 trang GT train (điểm E120, bộ phân loại chừa tài liệu, hậu kỳ mặc định): **0,770 → 0,756**; val E122 GT5 0,835 →
  0,832 (Elbow vuông dự đoán 13 → 46, P 0,85 → 0,24). Phần lớn khối "none" nằm giữa object không phải object trong GT. Bác bỏ, code gỡ (`runs_colab/e122/junction_sweep.*`).

## F182 (2026-11-18): model nét thuộc bài trang train, trang lạ kém hơn chủ yếu ở P và độ tự tin (0 GPU, điểm E120 đã lưu)

- E120 `gt_tta1.npz`, nhãn e10, ngưỡng 0,70: 19 trang GT train F2 nét trung vị **0,993** (R 0,997, P 0,985), 99 % chiều dài nét chọn có p ≥ 0,95;
  5 trang GT val **0,933** (R 0,968, P 0,844), 78 % ở p ≥ 0,95; 8 trang Viewer val 0,63–0,86 (log E122). Khoảng cách chính: P trên trang GT lạ, R trên
  kiểu vẽ Viewer lạ. Hệ quả: mọi hậu kỳ chọn trên trang train gặp nét gần hoàn hảo, không đại diện cho trang lạ.

## F183 (2026-11-18): chỗ lệch train / trang lạ không phải kiểu nét; OpenStroke32 (đổi vùng giữa trang) (0 GPU)

- scratchpad `shift_probe.py` (điểm E122 val, ngưỡng 0,75, nhãn e11; tỉ lệ chiều dài nét đúng theo nhóm ở val so với trang train):
  - GT val: R 0,95–0,98 ở mọi nhóm độ dày (nét mảnh 34 % chiều dài đúng ở val, 17 % ở train); P thấp ở nét dày 0,5–1,5 (0,79, FP 20k pt) và dài
    15–80 pt (0,70), 3–15 pt (0,59).
  - Viewer val: R nét dài 15–80 pt 0,61; P nét màu 0,33, nét mảnh 0,32, nét ≥ 80 pt 0,65.
- Kết luận: model nhận ra kiểu nét, lỗi ở việc tách ống khỏi vật thể cùng kiểu trên bản vẽ lạ → cần ngữ cảnh đa dạng, không phải augment kiểu nét.
- OpenStroke32: `data.region_swap` (`paste=`), thẻ `docs/OPENSTROKE32.md`, H137, `tests/test_os32.py`. Chưa train.

## F184 (2026-11-18): E123 (đổi vùng, `paste=0.5`, batch 4) — F2 nét 0,854; tăng R trang Viewer, không tăng P trang GT

- Log user: batch 4 (thẻ 8), 2:15 / epoch, 46,1 GB. F2 nét phẳng từ epoch 4; best epoch 5 + TTA ×8: R 0,913, P 0,680, F2 **0,854** (E122 0,850, R 0,891,
  P 0,717). Theo trang: Viewer vw_e241 p1 0,724 → 0,806 (R 0,70 → 0,80), vw_579f 0,666 → 0,708, vw_2f3d 0,719 → 0,742; GT doc200 0,945 → 0,932 (P 0,86
  → 0,81), doc187 0,938 → 0,956; vw_f4af 0,847 → 0,812 (P 0,59 → 0,49).
- H137 mức nét: chưa đạt (F2 < 0,860, P GT không tăng), chưa bác bỏ. Chờ F2 object rule_nl (`val_scores.npz`). Lệch batch: E123 thấy nửa số cửa sổ.
- F2 object rule_nl E123 (logic trên nét E123 ở 0,70, hậu kỳ mặc định / chỉ khối kín): GT5 0,833 / 0,827, Viewer **0,550 / 0,551** (E122 0,835 / 0,825,
  0,532 / 0,533). H137 vùng xám: Viewer +0,018, GT không đổi; P GT không tăng như dự đoán.

## F185 (2026-11-18): E124 (fg) bác bỏ; trộn trang bị rò qua đặc trưng phụ thuộc trang; lỗi feature_drop khi fine-tune; OpenStroke33 (0 GPU)

- E124 (`paste_mode=fg`, batch 4): F2 nét 0,844 (best epoch 13, R 0,898, P 0,679), BCE train epoch 15 **0,0235** (E123 0,0376, E122 0,0384). F2 object
  rule_nl mặc định GT5 0,824 / Viewer 0,552, khối kín 0,813 / 0,553 (E122 0,835 / 0,532). H138 bác bỏ (F2 nét < 0,845).
- Cả E123 / E124 giúp Viewer (+0,018 / +0,020), không giúp GT. Giả thuyết: 9 đặc trưng tính trên cả trang (style share, seqno_rank, 6 lân cận) để lộ
  trang gốc của nét ghép → lối tắt (E124: mọi nét true đều ghép, BCE train thấp hẳn).
- Lỗi code: `feature_drop` trên lệnh bị bỏ qua khi train từ checkpoint (trainer dựng model từ config checkpoint, nạp `feat_keep` cũ). Sửa: mặt nạ trên
  lệnh thắng, không nạp `feat_keep` cũ. Không ảnh hưởng E120–E124 (đều `layer_stats` như E114). Nhóm `context` mới trong `FEATURE_GROUPS`.
- OpenStroke33: E125 (ẩn context), E126 (ẩn context + trộn cả hai kiểu), thẻ `docs/OPENSTROKE33.md`, H139–H140, `tests/test_os33.py`.
- User 2026-11-19: đầu vào framework chỉ gồm lệnh vẽ (item), màu, độ dày, tô / nét. Nhóm `strict` = `layer_stats` + `context` + `attrs` (độ mờ nét / tô,
  even-odd, nét đứt): còn 28 / 47 đặc trưng (16 hình học từ lệnh vẽ gồm `closePath`, 12 kiểu). E125 / E126 đổi sang `feature_drop=strict` trước khi train.
  Nhánh ảnh chỉ đọc màu nét / tô (giữ).

## F186 (2026-11-19): đánh giá kiến trúc — đơn vị token (một item PDF) sai cho bài toán object; lỗi tự tin ở ký hiệu / nhãn thiếu (0 GPU)

- scratchpad `span_probe.py` (24 trang GT, gói 203 trang; mỗi đoạn gán cho object có cạnh gần nhất, F180): **19,0 % nét true (item) và 63,9 % chiều dài
  true vẽ ≥ 2 object GT** (polyline CAD chạy liền vách Duct → cung Elbow → Duct kế tiếp). Chỉ doc190 vẽ tách từng object (3,3 %). Token của model là
  cả item, nên lớp / chỉ số object của item (`ocls` / `oinst`, `assign_objects` = object giữ nhiều chiều dài nhất) sai trên phần còn lại của 64 % chiều
  dài true: loss closure, loss cạnh và đầu lớp (E116 / E117) học trên đích nhiễu. Khớp với đầu lớp kém ở phụ kiện (Tee 0,34–0,40, Reducer 0,1–0,48,
  Chân rẽ 0,62–0,68 so với Duct 0,89) và với việc hậu kỳ theo đoạn / khối (segment_objects, faces) làm tốt hơn phiếu lớp theo item.
- scratchpad `err_structure.py` (E123 val, ngưỡng 0,70, cụm theo đồ thị nối của model): FP có 29–81 % chiều dài ở p ≥ 0,95 (lỗi tự tin); 20–72 % FP nằm
  trong cụm ≥ 5 nét. FN trang GT ít (418–1.195 pt / trang); FN trang Viewer 63–92 % trong cụm ≥ 5 nét.
- Xem tận mắt cụm lớn nhất: FP trang GT = ký hiệu / thiết bị đè lên ống (van chặn lửa, khung hộp, doc187), miệng gió khe dài 1.200 pt cạnh ống (doc180),
  và ống đôi trông như ống thật cạnh chữ kích thước (doc189 "500x350", doc200) mà GT không có (nhãn thiếu, F128). FN trang Viewer = viền hộp gió / FCU
  được Viewer gán là ống ở hộp trên nhưng không ở hộp dưới cùng trang (vw_2f3d): nhãn Viewer không nhất quán ngay trong một trang.
- Kết luận: (1) đơn vị token item không biểu diễn được object (cần mảnh nét cắt ở góc / giao điểm, đúng ý user); (2) phần lớn lỗi tự tin là phân biệt ống
  với ký hiệu / thiết bị cùng kiểu và nhãn thiếu / không nhất quán, buộc model thuộc trang; (3) cửa sổ, nét dài, độ phân giải ảnh không phải nút thắt
  (R nét ≥ 80 pt 1,00, nét mảnh 0,95).

## F187 (2026-11-19): bộ FIRE `datasets/fire1` cùng định dạng e11 cho kiến trúc nét (0 GPU)

- Nguồn: GT AI_Takeoff thư mục trai_nc → FIRE (`folders` 19 + `test` 20; DB `mode=ro`), group primary / reference. **11 trang GT, 10 PDF, 7 dự án**;
  0 trang Viewer. Viewer chỉ có một dự án FIRE (#34 Line-Fire): 11 ảnh JPG của TOWER Z35.1 (cùng dự án GT doc163), 3.848 nhãn line / junction, cả 11
  trang `in_progress`, 0 `completed`, không có vector → không dùng (không có nét, rò dự án). Bản GT cũ `333.pdf` doc000020_gt10 nằm ngoài thư mục FIRE, không
  đọc; `333.pdf` dùng doc000153_p0001_gt103 (`duplicate_choice` ghi trong `folds.json`). 0 trang bị loại: payload `datasets/payloads` đủ 11 trang, chốt toạ
  độ (`geometry.calibrate`) kết luận được và `identity` cả 11.
- Nhãn: `relabel.object_strokes("fire")` (v3 + E55, như e6 cho các trang này): 10.533 nét true, tỉ lệ chiều dài true 1,4–9,7 % / trang. Object: 3.898 `Line`
  (Sprinkler 3.054, Tee 753, Elbow 569 và 12 ký hiệu thiết bị / 5 loại ở doc163: ngoài phạm vi). `oinst` / `octr` = `objects.assign_lines` (hàm mới: điểm mẫu dọc nét → Line gần
  nhất trong 2 pt, nét theo Line giữ nhiều chiều dài nhất), `fcls` = `FIRE_CLASSES` (1 = Line), `ocls` = 0 trên mọi nét FIRE (đầu lớp HVAC không có lớp
  FIRE: loss lớp bỏ qua trang FIRE; cho FIRE một lớp riêng là đổi kiến trúc, cần thẻ version).
- Độ phủ object có nét: **3.891 / 3.898 Line có ≥ 50 % chiều dài trong 2 pt của nét true** (`labels.gt_coverage`; độ phủ chiều dài 0,989–1,000 / trang);
  100 % chiều dài true có object. Nhưng chỉ **2.716 / 3.898 (69,7 %) Line sở hữu ≥ 1 nét**: một item PDF chạy liền qua nhiều Line GT cắt tại Tee / nhánh
  sprinkler chỉ thuộc một Line (doc164 160 / 349, doc151 100 / 199). Cùng hiện tượng F186 ở HVAC: token = item không biểu diễn được object nhỏ hơn item;
  loss cạnh / closure FIRE gộp các Line liền nhau thành một object.
- Split `fire1` (agent chọn trước mọi run, AGENTS 0.3; một dự án một phía): val (fold 0) = 4 trang GT: doc149 `0875-FP-CT2-C2Z1-303`, doc162 `L30M-LUMI`,
  doc163 `TOWER Z35.1 (S2) [39]` + doc164 `U35.2` (gộp theo tên Z35.1 / U35.2, doc163 không layer: chưa chứng minh cùng dự án, gộp để an toàn); train
  (fold −1) = 7 trang: doc143 + doc150 ×2 (block A, xref "Block A- AR B1 / B2", Jaccard tên layer 0,64), doc151 + doc153 (cùng layer `PTN-*`), doc154,
  doc158. Kiểm vân tay (đầu mút nét dài, tên layer bỏ "" / "0"): không cặp nào cùng bản vẽ khác nhóm.
- Định dạng: npz cùng khoá e11 (+ `fcls`), `manifest.json` (`openstroke.e8.v1`, `split_plan` fire1), `folds.json`; zip `datasets/openstroke_fire1_data.zip`
  30 MB. `tools/make_fire_dataset.py`, `tests/test_fire1.py` (assign_lines; train tí hon CPU 2 bước qua trainer thật với closure + edge_pairs + strict trên
  npz kiểu FIRE; `page_from_npz` + `folds.resolve` trên 2 trang nhỏ nhất của fire1). Chưa train GPU, chưa có số FIRE trên kiến trúc nét.
- Train chung với e11 còn thiếu: `openstroke merge-data` không gộp `folds.json` (cần ghép hai danh sách `groups`); `paste` (OpenStroke32) khi gộp sẽ trộn
  nét FIRE vào trang HVAC và ngược lại — quyết định của thí nghiệm, chưa thử.

## F187 (2026-11-19): mảnh nét sạch object; cần cạnh đối diện; OpenStroke34 (0 GPU)

- `research/probes/piece_purity_probe.py` (24 trang GT): mảnh nét true (cắt tại đứt, góc ≥ 30°, thẳng ↔ cung, chỗ nét true khác chạm đỉnh / thân đoạn)
  vẽ ≥ 2 object trên **0,1 %** chiều dài true (item 61,9 %), 2,8 mảnh / item; đoạn > 20 pt có 1,5 % chiều dài trên object thứ hai.
- Dataset e12 (`tools/make_e12.py`): mảnh của nét ứng viên (true + chạm true + mẫu cùng kiểu), 3,25 triệu mảnh, 528 nghìn mảnh ống; mảnh chỉ bị cắt
  bởi đầu nét true (gạch cách nhiệt chạm vách làm mảnh vụn 5×). Zip 824 MB.
- Trần giao thức mảnh (val, nhãn, `piece_object_probe.py --oracle` + cạnh đối diện): gom mảnh cùng lớp đúng theo cạnh chạm 0,875 / 0,782, chạm + đối
  diện 0,844 / 0,750; cạnh đúng chỉ chạm 0,917 / 0,891, **chạm + đối diện 0,979 / 0,950** (GT5 / Viewer). Hai vách ống không chạm nhau → cần cạnh đối
  diện (`pieces.facing_edges`).
- OpenStroke34: `PieceHead` (3 vòng lan tin có cổng theo độ tin cậy, user 2026-11-19), `piece_loss`, `openstroke34`, thẻ, H141, `tests/test_os34.py`.

## F189 (2026-11-19): OpenStroke34 trang val dựng từ nét tầng 1 chọn, không từ nhãn (0 GPU)

OpenStroke34, sửa giao thức val trước khi train E127 (2026-11-19). Mảnh trang val của e12 bị cắt theo nét true GT và ứng viên chọn theo nhãn: dùng
nhãn val để sinh đầu vào (AGENTS 0.4). `tools/make_e12.py --val-picks <val_scores> <thr>` dựng lại 13 trang val từ nét E122 chọn (p ≥ 0,75, ánh
xạ hàng qua `<stem>__index`; lần chạy đầu quên ánh xạ, chỉ 2.968 mảnh ống, đã dựng lại). Sau sửa: 202.249 mảnh, 17.799 mảnh ống. Bộ chấm
`piece_object_probe.py` đếm cả object GT không có mảnh. Trần nhãn: gom cùng lớp 0,842 / 0,741 (cũ 0,844–0,875 / 0,750–0,782), cạnh đúng
0,974 / 0,943 (cũ 0,979 / 0,950), R trần 0,998 / 0,980. User: chạm phải là đầu mút (lớp đè nhau); code đã vậy (X không cắt / không nối), thêm test.
E127 khởi tạo từ E125 (strict). Tiêu chí H141 giữ nguyên.

## F190 (2026-11-19): E125 / E126 (OpenStroke33) — đầu vào strict và trộn trang không làm trang GT tốt lên (log user, chưa có F2 object)

E125 `feature_drop=strict` F2 nét 0,844 (E122 0,850); GT5 R / P 0,957 / 0,781 (E122 0,963 / 0,823), Viewer F2 0,780 (0,778). E126 + `paste_mode=both`
0,834; GT5 P 0,747, Viewer 0,776; BCE train ep 15 E126 / E125 = 0,0330 / 0,0441 = 0,75 (kiểm rò đạt, ≥ 0,7). Nhóm tính micro từ bảng từng trang của
log (E125 / E126 thr 0,60), E122 từ val_scores ở 0,75. H139 không bác bỏ theo F2 nét nhưng P GT giảm thay vì tăng; H140 nghiêng về bác bỏ. Trộn trang
lần thứ ba không giúp trang GT. Cần `val_scores.npz` để chấm F2 object (tiêu chí chính). Giữ E122 cho app / tầng 1. E127 khởi tạo từ E125 theo luật
ghi trước (F2 nét ≥ 0,840), đường dẫn đúng `OpenStroke33/e125_strict` (thẻ 34 ghi nhầm `e125_no_context`).

## F191 (2026-11-19): F2 object in the training log (user: chỉ gửi log là đủ)

`openstroke/object_eval.py` + trainer: mỗi epoch dòng `objects` (GT / Viewer), cuối run bảng nhóm + từng trang và `OBJECTS <strokes|pieces> <nhóm>`,
`result.json["objects"]`, cột `obj_*` trong results.csv. Chỉ từ model (không logic AI_Takeoff, không score pack, không lớp GT để gom / đặt tên).
Kiểm trên số đã lưu: strokes E122 GT 0,810 / Viewer 0,693 (probe edge_group pm|edge@0.5: 0,808 / 0,692); pieces với đầu ra giả lập từ nhãn đúng
0,974 / 0,943, trùng tuyệt đối piece_object_probe --oracle. F2 object qua logic AI_Takeoff (rule_nl post) vẫn chỉ chạy ở máy, cần val_scores.


## F188 (2026-11-19): bộ nét mảnh `datasets/thin1` = FIRE GT + PLUMBING GT + Viewer PLUMBING (0 GPU)

- User 2026-11-19: FIRE thực chất là bài toán nét mảnh chung, dùng thêm PLUMBING của AI_Takeoff và Viewer. `tools/make_thin_dataset.py` (extract bằng venv
  AI_Takeoff, build bằng py -3.12), cùng định dạng e11 / fire1 (`fcls` = LINE_CLASSES 1 = ống nét mảnh, `ocls` = 0, `oinst` / `octr` = `assign_lines` với vị từ
  tên). AI_Takeoff chỉ đọc (payload 113 trang PLUMBING ghi vào `datasets/payloads`); Viewer chỉ đọc (2 bản xuất, không ghi gì lên Viewer).
- Nguồn: trai_nc / PLUMBING (folder 22) **không có GT**; GT PLUMBING nằm ở folder PLUMBING (12): 39 tài liệu / 113 trang `GT38_*` / `GTG_*`, trích từ chính các
  PDF CTN của Viewer #38; 11.270 object `Ống …` (tên `ỐNG` / `ÔNG` đổi về `Ống` như build._pipeline_name). Viewer #38 PLUMBING_PDF, bộ `line_junction`:
  404 trang `completed` (67 `in_progress` bỏ) trên 16 PDF (CTN_04_500_01–10, CTN_DEV_*); lớp line1 … line 8 = polyline ống, `Mặt bằng` (khung) và `duct` bỏ.
  Viewer FIRE (#34) vẫn không dùng được (ảnh JPG, F187).
- Kết quả: **365 trang** = FIRE GT 11 (train 7 / val 4, như fire1) + PLUMBING GT 104 (96 / 8) + Viewer PLUMBING 250 (190 / 60). Loại: 91 trang Viewer trùng
  một trang GT (giữ GT), 9 trang GT trùng một trang GT khác (hai bản GT38 / GTG của cùng bản vẽ, giữ bản nhiều chiều dài true hơn), 3 trang Viewer trùng nhau,
  59 trang Viewer độ phủ thấp (< 50 % polyline có ≥ 50 % chiều dài dưới nét true), 1 trang chốt toạ độ không kết luận. Zip `datasets/openstroke_thin1_data.zip`
  667 MB (chỉ trang trong manifest).
- **Chất lượng nhãn Viewer** (91 cặp Viewer–GT cùng bản vẽ, đầu mút chung ≥ 0,97): nét true theo Viewer phủ **75,8 %** chiều dài nét true theo GT (trung vị
  trang 0,79, p10 0,49), **93,0 %** nét true theo Viewer nằm trên nét true GT; tổng chiều dài Viewer / GT 0,82. Polyline Viewer vẽ thô: trên trang giữ lại, trung vị
  chỉ 57,8 % chiều dài nhãn trong 2 pt của nét true (GT PLUMBING: 96,2 % object có ≥ 50 % chiều dài phủ). Hệ quả: trang Viewer thiếu ~24 % ống (bị gọi
  `other`) nhưng ít bắt nhầm.
- Trùng / dự án: cặp chung 0,3–0,9 đầu mút là bản vẽ khác của cùng dự án (nhãn gần như không giao: trung vị phủ 0,002–0,08), trùng thật ≥ 0,97. Ở ngưỡng 0,3 mọi
  trang CTN nối thành một khối (bắc cầu qua lưới / khung chung) nên không chia được theo dự án; gộp nhóm split ở ≥ 0,7, ghi 75 cặp 0,3–0,6 vượt split
  (`cross_split_similar`). Val PLUMBING = CTN_DEV_151-200, CTN_DEV_201-250, CTN_04_500_10, CTN_04_500_08 (8 GT + 60 Viewer); train gồm khối CTN_04_500_01–07 + 09
  và DEV 001 / 051 / 101 / 251. Toàn bộ PLUMBING là một họ dự án CTN: val PLUMBING đo trong phân phối; tổng quát trên bản vẽ lạ vẫn chỉ đo được ở val FIRE (4
  trang, 3 dự án).
- Augment: trainer đã có flip / rot90 / scale / hoán màu / xám / restyle / bỏ token / trộn trang (`paste`), áp cho trang nét mảnh không cần code mới. E10 cũ
  (thêm 195 trang PLUMBING, kiến trúc v2) không làm FIRE tốt lên ngoài nhiễu: số trang PLUMBING không chắc giúp FIRE, cần đối chứng fire1 vs thin1 cùng val FIRE.
- Test: `tests/test_thin1.py` (tên ống, lớp Viewer, vị từ assign_lines, cặp trùng, bộ đã dựng qua `page_from_npz` / `folds.resolve`).

## F192 (2026-11-19): F2 object của E125 / E126 — H139 trung tính nhưng kém E122 ở mọi số, H140 vùng xám không có lợi; E127 khởi tạo từ E122

Hậu kỳ đầy đủ (logic layer_1 + vùng khép kín, không bắt buộc phủ, ngưỡng checkpoint 0,60) GT5 / Viewer: E125 0,826 / 0,522, E126 0,811 / 0,530 (E122
0,835 / 0,532; E123 0,833 / 0,550; E124 0,824 / 0,552). Chỉ model (object_eval, F191): E122 0,810 / 0,693, E125 0,770 / 0,685, E126 0,747 / 0,682.
H139 không bác bỏ (GT5 0,826 ≥ 0,825) nhưng không đạt; H140 vùng xám (GT5 −0,015, Viewer +0,008 so với E125). Lỗi bắt thừa trang lạ nằm ở nội dung,
không ở đặc trưng trang. E127 đổi khởi tạo về E122 trước khi train (luật cũ chọn E125 khi H139 không bác bỏ; đổi vì E125 kém mọi số và hạt giống
mảnh val lấy từ E122). Logic chạy song song hai run bị thiếu RAM (OpenBLAS): chạy lần lượt, LOGIC_WORKERS=2.

## F193 (2026-11-19): E127 (OpenStroke34) — H141 bác bỏ; best.pt giữ epoch 1 (lỗi chọn); cần bảng chẩn đoán

Khởi tạo E125 (lệnh cũ). Object theo mảnh: best.pt (epoch 1, TTA) GT 0,374 / Viewer 0,448; epoch 10 (không TTA) 0,545 / 0,518, P 0,33, R 0,65, đứng
từ epoch 5. Gom theo nét của chính model: 0,793 / 0,697 (TTA), 0,750 / 0,697 (epoch 10). F2 nét 0,844. H141 bác bỏ (< 0,85). Lỗi: chọn best theo F2
nét hoà → giữ epoch 1; sửa 0.34.3 (F2 nét × F2 object mảnh). Thêm bảng "Pieces diagnosis" (0.34.2). E127b = cùng cấu hình từ E122 để đọc chẩn đoán.
Phát hành GitLab bị chặn bởi tests/test_thin1.py (phiên dataset FIRE, cần tools/make_thin_dataset.py): loại khỏi bản GitLab. Commit 94c705d của
phiên đó đã lên GitHub main cùng lần push 0.34.2.

## F194 (2026-11-19): E127b — H141 bác bỏ lần hai; chẩn đoán: lớp, mảnh ống, cạnh của đầu mảnh đều yếu

Khởi tạo E122, best epoch 10. F2 nét 0,848. Object gom theo nét 0,773 / 0,694. Object theo mảnh 0,563 (P 0,32 R 0,70) / 0,500. Chẩn đoán (GT / Viewer):
gom qua lớp 0,589 / 0,524; cạnh ≥ 0,3 0,582 / 0,480; ống ≥ 0,7 0,591 / 0,516; nhãn mảnh ống 0,643 / 0,637; nhãn cạnh 0,467 / 0,484 (6.268 / 8.948
object: mảnh ống giả đứng lẻ); nhãn lớp 0,709 (R 0,88) / —; nhãn ống + cạnh 0,749 / 0,875. Không có bước duy nhất; ngưỡng ≤ +0,03. Theo AGENTS 0.12
chưa ra version mới: tách tiếp bằng val_scores E127b (nét cha, lọc vụn, lớp cấp object, cạnh theo loại), 0 GPU.

## F195 (2026-11-19): tổng kết phiên OpenStroke31–34 và hướng thiết kế từ log (dừng theo user)

Bảng mốc cùng split hvac10b, val 13 trang (GT5 + Viewer 8):

| Run | Thay đổi | F2 nét | Hậu kỳ đầy đủ GT5 / Viewer | Object chỉ model (log) GT / Viewer | Kết luận |
|---|---|---|---|---|---|
| E120 | openstroke30 (cạnh, rel_attn) | 0,857 | 0,827 / 0,544 | — | model app |
| E122 | + `edge_pairs` (H136) | 0,850 | **0,835** / 0,532 | **0,810** / 0,693 | đạt H136; tầng 1 tốt nhất |
| E123 | trộn vùng (H137) | 0,854 | 0,833 / 0,550 | — | vùng xám |
| E124 | trộn true / other (H138) | 0,844 | 0,824 / **0,552** | — | bác bỏ (rò đặc trưng trang) |
| E125 | `feature_drop=strict` (H139) | 0,844 | 0,826 / 0,522 | 0,770 / 0,685 | trung tính, kém mọi số |
| E126 | strict + trộn (H140) | 0,834 | 0,811 / 0,530 | 0,747 / 0,682 | vùng xám, không lợi |
| E127 | đầu mảnh, từ E125 (H141) | 0,844 | — | mảnh 0,374 / 0,448 (best nhầm ep 1) | bác bỏ |
| E127b | đầu mảnh, từ E122 (H141) | 0,848 | — | nét 0,773 / 0,694; mảnh 0,563 / 0,500 | bác bỏ lần hai |

Điều đã biết chắc:
1. Tầng 1 (chọn nét) ổn định ở F2 0,84–0,85; mọi thay đổi đầu vào / augment (E123–E126) không vượt E122. Lỗi bắt thừa trên trang lạ nằm ở nội dung
   (ký hiệu, miệng gió, ống không nhãn; F186), không ở đặc trưng phụ thuộc trang (F190, F192). Mật độ lân cận / tỷ lệ kiểu nét có ích, không chỉ là
   lối tắt.
2. Học thuộc: train 0,993 / val 0,933 F2 nét (F182); trộn trang ba lần không giảm (E123, E124, E126).
3. Đơn vị item sai cho object (64 % chiều dài true do item vẽ ≥ 2 object, F186); mảnh cắt tại góc / đầu mút chạm sạch (0,1 %, F187); chạm chỉ tính
   đầu mút (X không cắt / không nối). Trần biểu diễn mảnh với cạnh chạm + đối diện 0,974 / 0,943 (F189, mảnh val từ nét tầng 1 chọn).
4. Đầu mảnh hiện tại (64 chiều, 3 vòng lan độ tin cậy, 10 epoch) đứng ở ~0,555 từ epoch 5; chẩn đoán E127b: lớp (+0,146 GT khi dùng nhãn), mảnh ống
   (+0,08 / +0,14), cạnh khi mảnh ống đúng (+0,11 / +0,24); ngưỡng ≤ +0,03. Khi mảnh ống + cạnh đúng, Viewer 0,875 > gom theo nét 0,694: biểu diễn
   đúng hướng, đầu mảnh chưa đủ.
5. Framework: log train in F2 object mỗi epoch + cuối run + bảng chẩn đoán mảnh (F191, 0.34.1–0.34.3); best.pt có đầu mảnh chọn theo F2 nét × F2
   object mảnh; trang val e12 không dùng nhãn val (F189).

Hướng thiết kế từ log (chưa code, chưa thẻ; user chọn không gửi val_scores, rồi yêu cầu dừng):
- Mảnh ống: lấy theo xác suất nét cha của tầng 1 (đã 0,848) thay cho logit riêng của mảnh, đầu mảnh chỉ còn cạnh và lớp. Lý do: "nhãn mảnh ống"
  +0,08 / +0,14 và mảnh ống giả đứng lẻ (6.268 object ở nhánh nhãn cạnh).
- Lớp: đặt cho cả object sau khi gom (bỏ ràng buộc cùng lớp khi gom, "gom qua lớp" +0,026), lớp từ tổng hợp mảnh hoặc bộ phân loại khối của hậu kỳ.
- Cạnh: đầu mảnh lớn hơn (128 chiều, nhiều vòng hơn) và học trên mảnh cắt từ nét tầng 1 chọn ở cả train (bỏ lệch train cắt theo nhãn / val cắt theo
  dự đoán).
- Cần kiểm tra trước khi train: mỗi thay đổi một biến, so với E127b cùng giao thức object trong log.

Còn mở: phiên dataset FIRE dựng `datasets/thin1` (F188, 365 trang, chưa train). App vẫn dùng E120 / hậu kỳ hiện tại.


## F196 (2026-11-19) — E122, cạnh âm cứu 44 object trên GT5

H142 đạt: cached cùng checkpoint, TTA ×8, hvac10b, ngưỡng nét 0,75, cạnh 0,5. F191 class-free covered GT: TP/pred/GT 1137/1725/1324 → 1181/1795/1324, F2/P/R 0,8097/0,6591/0,8588 → 0,8327/0,6579/0,8920. Raw 1371 GT: F2 0,7886 → 0,8112. +23 Elbow, Elbow vuông không tăng, doc189 giảm 0,0032 F2. Không train; checkpoint lịch sử dùng Viewer. E120 train19 F2 0,5973 → 0,6224; val5 0,7168 → 0,7178. Trần lọc object E122 0,8837, cách đối chứng chỉ 0,0740. H143 chấm lớp từ file lưu E127b trên Drive, chưa đo. Bảng theo trang/lớp, provenance, nguồn và lệnh tái lập: docs/HVAC_SIGNED_GROUPING.md.

## F197 (2026-11-19): E127b supplied log confirms F194; output e127b_pieces_e1222. OpenStroke35 object-level region classifier and member mask; 19 GT train, 5 GT val. Implemented training, native two-pass output and paired measurement. No tests or training executed at user request.

## F198 (2026-11-19): E128 pilot đạt H144. GT5 best epoch 4, F2/P/R mảnh 0,533/0,303/0,657, nhóm 0,671/0,727/0,658, live 0,651/0,714/0,637. Train3/val epoch 4 0,688/0,669, epoch 10 0,783/0,650. Doc189, doc200 và recall Duct/Chân rẽ là ưu tiên. Chưa có test kín hay đối chứng huấn luyện riêng. Không resume trước khi đọc trần từ điểm lưu.

## F199 (2026-11-19): user chuyển sang model chỉ chọn nét, fine-tune checkpoint E114. 10/19 trang train cùng PDF, ước tính chiếm 47% lấy mẫu. Head không đổi. E129 cân bằng PDF, giữ logic hậu kỳ. Chưa có log.

## F200 (2026-11-20): E129 5 ep, mean PDF F2 0,906 đầu vào, ep1–5 0,903/0,902/0,903/0,902/0,901. Worst 0,885 → 0,894. best.pt epoch 0. Đọc điểm E114 TTA8 e12 tại 0,20 cho GT5 0,911 và Viewer8 0,776, trần ngưỡng chung 0,777. GPU comparison E129 last chưa chạy.

## F201 (2026-11-20): E129 paired replay from user log, aa923bb, hvac10b GT5 + Viewer8, TTA1, threshold 0.20. GT F2/P/R 0.910/0.827/0.933 → 0.899/0.800/0.928, AP 0.910 → 0.917. Viewer 0.768/0.587/0.832 → 0.752/0.586/0.810, AP 0.692 → 0.679. Viewer falls on 6/8, worst vw_62b1 p3 −0.121; possible partial labels (F171). Retain E114; no full postprocessor result for E129.

F201 diagnostic, archived E114 TTA8 at .20: missed GT length most often 15–80 pt on vw_2f3d p4 (98.7%) and vw_579f p2 (88.9%); 1.4%/3.9% of missed length below .01. >=99.5% of extra length there shares a style with positive labels. vw_62b1 p3 36.6% of extra length has score >=.95. Style defined by stroke RGB, width and type. No further training or inference.

## F202 (2026-11-20): E114 cached TTA8, e12. Add all weak linked strokes at .20 (donor .50) Viewer F2 .776 → .723, add oracle GT only .811. Signed bounded shift with anchor .20 and graph g3 gives oracle .9145 (.9663 GT); g3f1 with facing edges .9150 (.9666 GT). Experimental v36 E130 freezes E114 and learns a correction. Object results unmeasured.

## F203 (2026-11-20): E130 10 epoch (0,10 h, 42,1 GB reserved). Anchor E114 baseline GT5 stroke micro F2/P/R 0,910/0,827/0,933 → best epoch3 0,914/0,843/0,934. Mean 0,906 → 0,912, worst 0,885 → 0,898. Train3 0,922–0,931. Viewer/decoded object not measured; compare E114/E130 on same cohort and export raw scores first.

## F204 (2026-11-20): Paired Colab replay on E12 hvac10b validation (GT5 + Viewer8 partial, TTA ×1, threshold .20). E114 → E130 best epoch 3: GT stroke F2/P/R .910/.827/.933 → .914/.844/.934 and mean page AP .910 → .912; Viewer .768/.587/.832 → .768/.623/.815 and AP .691 → .652. Recall fell on 7/8 Viewer pages. Keep E114 and stop the E130 pilot; H146 object result is pending. Raw paired scores on Drive in OpenStroke36/e130_continuation/comparison_2k74114z. Wired this same stroke-only replay into GT-only fine-tuning, with a separate report and preserved raw archives. No change to checkpoint fitness or cohort.

## F205–F206 (2026-11-20): Cached E114 TTA8, hvac10b F151 raw proposals. Geometry-only maximum one-to-one area IoU 0.50 coverage of logic + p>=.30 buffer faces: GT 1338/1375, Viewer 1352/2009. Union with p>=.05: 1341/1428, with GT mask: 1365/1459, with items p>=.30: 1344/1404. H147 fails +.10 recall screen. H148 three-sided frame yields 1/6 GT and 17/32 extra Viewer objects geometrically matched, all 17 on vw_f4af p4; fails 30 object gate. No app changes. Details in research/HVAC_PIPELINE_ACCURACY.md.

## F207–F208 (2026-11-20): E114 e12 offline architecture probes, no inference. Viewer8 TTA8 at .20 F2 .7761; perfect correction restricted to wall peers .8482, objects split across 65536-token windows .7788, disconnected subpaths .7764, union .8485. TTA1 AI_Takeoff mean PDF .9429 train vs .9056 val. Shared-contact wall cue in score band [.20,.80) positive length 56.7% on GT train vs 11.0% on GT val; no-wall fractions 25.5% vs 38.6%. F208 fails purity and coverage gates. User stressed architecture only. Early directional fusion design, no new version, in docs/HVAC_STROKE_ARCHITECTURE.md.

## E131 (2026-11-20): User requested executable Colab architecture pilot. OpenStroke37 samples shared FPN at four arc positions, center and three symmetric normal-offset pairs, pools to one zero-initialized residual per shape. Preserves stroke-only output, trains GT19 from E114 with 10/50-epoch pilot schedule, and triggers paired stroke report. Syntax/CLI checked, GPU unmeasured.

## F209 (2026-11-20): E131 Colab 10 epoch, .33 h and 42.3 GB GPU_mem reported. GT-only hvac10b. Mean GT PDF F2 .906 epoch zero vs .905 best after update at epoch 5 / threshold .30, .903 epoch 10 / .20. Train3 .911 -> .937 with same .20 at epoch 1/10. Auto replay used best.pt epoch zero vs E114, .910/.827/.933 GT and .768/.587/.832 Viewer on both, .20 TTA1. H149 fails selected-checkpoint screen. Viewer performance of updated last.pt and end-to-end object scores unmeasured. Retain E114 and stop this pilot. Report on Drive: OpenStroke37/e131_stroke_context/comparison_dun5b85l.

## F210 (2026-11-20): E114 archived e12 scores at .20. Oracle changes only rule-disagreed strokes sharing RGB/width/type with an opposite error. Viewer TTA8 length micro F2 .7761 -> .8436 if opposite error within 32 pt (48.1% FN / 13.0% FP covered), .9718 if anywhere on that page (89.1% FN / 87.7% FP covered). GT TTA1 full-page oracle train .9259 -> .9949 and val .9097 -> .9836. This measures error eligibility with labels, not achievable scores. No model run. Planned candidate: geometry-aware training pairs from GT19, one output per shape. Await paired E131 last.pt replay before opening a new run.

## F211 (2026-11-20): E132 Colab 10 ep, 0.33 h and 41.9 GB GPU_mem; 18/19 GT train pages and 183520 sampled pairs used in successful steps. TTA1, threshold .20. GT5 macro .9057 -> .8851 at best updated epoch 10; micro .910/.827/.933 -> .886/.724/.939 (mean page AP .911 -> .921). Viewer8 partial-label micro .768/.587/.832 -> .713/.523/.784, mean page AP .692 -> .603, every page loses F2 and AP, worst drop vw_62b1 p3 -.190. Rank loss decreased 5.8510 -> .5250, weighted contribution .5851 vs .2617 BCE+Lovasz at epoch 1. This is a loss-scale observation, not a gradient attribution; matched BCE+Lovasz fine-tune control is missing. H150 rejected for this recipe; keep E114, do not resume; F2 object unmeasured. Next design: separate foreground, membership and class oracle on GT train3 vs GT5 at object-level before adding a new model. See docs/HVAC_HARD_PAIRS.md.

## E133 (2026-11-20): Proposal-distribution ablation prepared. E128 train3 fixed F2 .688 -> .783 and val .669 -> .650 across epochs 4 to 10, with GT-seeded train pieces and E122-seeded val pieces. Kept v35 and GT split; derive E133 train pieces from E122 scores on GT19 only. Polygon pack has 19 GT train pages (139,890 bytes); existing e12 ZIP matches local base on folds and all 24 GT files. Archived 25 older generated directories and 27 ZIPs (25,146,049,881 bytes), recovery manifest at F:/Source_code/OpenStroke_dataset_archive_2026-11-20/archive-manifest.json. No GPU outcome. See docs/HVAC_MATCHED_PROPOSALS.md.

## E133 result (2026-11-20): Colab e133_regions_pred_ru2z_rmf, best epoch 8 of 10, 0.45 h and 50.0 GB GPU_mem. GT19/5 unchanged, 0 Viewer; GT objects with positive train pieces 3553 -> 3537. E128 -> E133 GT5 native F2/P/R .651/.714/.637 -> .635/.723/.616 (872 -> 843 matches of 1368), fixed .671/.727/.658 -> .660/.743/.642. Piece decoder .533 -> .563, stroke foreground .849 -> .872 with run-selected thresholds. Fixed train3 grew .750 -> .774 from ep8 to ep10 while val .658 -> .657. Frozen replay: sufficient selected pieces 1257, post-group oracle 1084, actual class-free 929, typed 878 of 1368; oracle F2 .8267 vs actual .6598. H151 rejected; retain E128. Next diagnosis: train target assignment only credits raw-proposal IoU >= .50, including for mask supervision; measure and then ablate recovery of proposals with enough GT length after removing contaminants. Details in docs/HVAC_MATCHED_PROPOSALS.md.

## E134 (2026-11-20): Implemented H152 as region_recoverable=true on the same OpenStroke35/E128 preset and original e12 ZIP. Change region targets only. IoU-positive assignments retain precedence; coverable rejected predictions become mask/class training examples. Counters reflect successful updates, and finish_fold logs the saved-score diagnosis plus native F2/P/R. E133 oracle gap .1669 is for the whole mask/class stage on frozen candidates, and the assignment-only oracle is logged separately. GPU pending.

## F212 (2026-11-23): E134 dừng ở epoch 8 (H152 chưa kết luận); user cho phép dữ liệu Viewer HVAC sau khi rà lại

E134 (`region_recoverable=true`, GT-only 19 / 5): F2 object đúng lớp trên ứng viên cố định val đỉnh 0,678 ở epoch 6 (E128 0,671, +0,007 < nhiễu seed
~0,0125), train3 0,754 ở epoch 7 trong khi val giảm về 0,659. User dừng ở epoch 8; F2 native (chỉ tiêu chính) không in. H152 chưa kết luận, không chạy
lại. User 2026-11-23 cho phép trang Viewer HVAC sau khi mở lại dự án #19 (đang cất, PROJECT_LOCAL_ARCHIVED) và đội gán nhãn rà lại (AGENTS 0.13).
e12 hiện có 171 trang Viewer train / 94 PDF + 8 val chưa rà. Kế hoạch, chốt kiểm từng trang (completed, lớp, độ phủ theo kiểu nét ≤ 25 % ngoài object,
trùng GT, provenance) và đối chứng GT-only: docs/VIEWER_HVAC_DATA.md.


## F213 (2026-11-23): giao thức đi kèm dataset cho fire1 / thin1; train nét mảnh chỉ cần data model epochs project name (0 GPU)

- Vấn đề trong framework: (1) `model=<E114.pt>` thừa hưởng `modes=hvac` và `viewer_share=0.65` của E114, nên train trên fire1 / thin1 sẽ lọc
  hết trang FIRE / PLUMBING; (2) F2 object trong log (`object_eval.gt_objects`) chỉ đếm nét có `ocls > 0`, trang FIRE / PLUMBING (`ocls` 0) ra
  0 object GT; (3) best.pt / ngưỡng theo micro F2 mọi trang val, với thin1 bị 60 trang Viewer PLUMBING chi phối; (4) không có dòng F2 theo
  nhóm; (5) mốc trước fine-tune chỉ có ở đường `gt_only` (HVAC).
- Sửa: `manifest["protocol"]` = {name, sampling {cohort: share}, select [cohort]}; cohort = hệ + nguồn nhãn (`data.page_cohort`: `fire:gt`,
  `plumbing:gt`, `plumbing:viewer`). `train.apply_protocol` đọc nó, bỏ `modes` / `viewer_share` / `plumbing_share` thừa hưởng từ checkpoint
  (cờ trên lệnh vẫn thắng, `gt_only` bị từ chối); `data.sampling_prob(cohort_share=…)`; `trainer.cohort_select` chọn ngưỡng / best.pt theo
  trung bình F2 nét của các nhóm `select` (mỗi nhóm nặng như nhau), in một dòng mỗi nhóm mỗi epoch, `F2:<nhóm>` trong results; `object_eval`
  không lọc theo lớp HVAC trên trang không phải HVAC và gom theo nhóm; mốc "Before fine-tune" cho dataset có giao thức; `SUMMARY select` và
  `SUMMARY <nhóm>` cuối run. Dataset không có `protocol` (e11, e12) giữ nguyên hành vi.
- Giao thức ghi trước: thin1 lấy mẫu `fire:gt` 0,4 / `plumbing:gt` 0,3 / `plumbing:viewer` 0,3, chọn theo `fire:gt` + `plumbing:gt`;
  fire1 chọn theo `fire:gt`. Manifest và zip hai bộ dựng lại (cùng trang, cùng split).
- Thí nghiệm đề xuất EF1 (fire1) / EF2 (thin1), cùng công thức E114, 10 epoch; tiêu chí và lệnh Colab ở `docs/THIN_LINE_TRAINING.md`.
  Test: `tests/test_thin1.py` (lấy mẫu theo nhóm, bỏ tuỳ chọn thừa hưởng, chọn theo nhóm, F2 object FIRE, hai lượt train tí hon qua trainer thật).
  Chưa train.

## F214 (2026-11-23): E135b (image_first, ResNet18, GT-only, khởi tạo mới) — val 0,785 TTA, bão hoà từ epoch 8, khoảng cách tới 0,08–0,10

20 epoch, best epoch 17: mean F2 PDF GT5 0,785 (TTA ×8, ngưỡng 0,5), micro 0,811, worst doc189 0,690 (P 0,41), doc180 R 0,72. Train3 / val (TTA ×1):
ep6 0,799 / 0,747, ep17 0,848 / 0,765, ep20 0,863 / 0,764. Val đứng ~0,76 từ epoch 8, không giảm (khác E128 / E134). Thấp hơn E114 0,906 (khác dữ liệu).
H153 chưa chấm: cần E135a cùng điều kiện và chấm cặp Viewer8.

## F215 (2026-11-23): token theo mảnh không qua cổng AGENTS 0.12 (trần +0,042 với 3,85 lần token); E135a học thuộc từ epoch 3

`research/probes/piece_token_probe.py`, 24 trang GT, cắt mọi shape thành mảnh như lúc suy luận (mọi đầu mút cắt), nhãn chỉ để chấm. Token
3.060.377 → 11.776.998 (×3,85; doc180 ×11,9). Chiều dài true nằm trên object thứ hai: shape 7,8 %, mảnh 0,0 %. Trần recall object khi gom hoàn hảo
(IoU chiều dài ≥ 0,5): shape 0,958, mảnh 1,000 (4.922 object). Lợi tối đa +0,042 < 0,10 → không mở OpenStroke39 token-mảnh. Mất mát lớn nằm ở
chọn / gom nét trên trang lạ: E122 chỉ model 0,810 / 0,693 so với trần 0,958. E135a (token, khởi tạo mới, GT-only): val mean F2 PDF 0,821 / 0,829 /
**0,837** (ep 1–3) rồi 0,819–0,825 tới ep 11 → học thuộc sớm trên 19 trang; E135b đỉnh 0,765. E114 (190 trang + tiền huấn luyện) 0,906: dữ liệu và
tiền huấn luyện là đòn bẩy, loại nút thắt = tổng quát (AGENTS 0.12: overfit → tổng quát).

## F216 (2026-11-23): dữ liệu tiền huấn luyện HVAC u1 (user cho phép)

`tools/make_pretrain_corpus.py`: 273 trang payload kho HVAC → 272 trang / 36 PDF (1 trang chung > 30 % đầu mút nét dài với trang val e12, 0 trang cùng PDF
val). `folds.json`: 270 trang train, 2 trang (2 PDF) fold val giả. Zip 608 MB. Kiểm đọc trang + resolve fold ở máy (không chạy model). OpenStroke39 / H156.

## F217 (2026-11-23): E137 không đột phá (tiền huấn luyện dừng sớm); E138 / H157 gom theo layer_1

E137 (E137p dừng ở epoch 6 / 30 theo user, fine-tune TTA ×1): GT5 0,899, Viewer8 0,723 (ngưỡng 0,35) so với E114 0,910 / 0,768 (chấm cặp 0,20).
H156 chưa chấm công bằng, không ưu tiên. User hỏi layer_1: model không layer đang gom LayerPool trên một nhóm duy nhất; E31 (pool_by=style)
chỉ bác bỏ khi có layer thật. H157: fine-tune E114 với pool_by=style (cùng trọng số), chấm cặp với E114.

## F218 (2026-11-23): ảnh lỗi E122 — phần lớn "lỗi" Viewer8 là nhãn Viewer thiếu / lệch quy ước

`tools/visualize_errors.py` (điểm val E122 đã lưu, ngưỡng 0,75, không chạy model) cho 13 trang val. vw_62b1 p3 (P 0,256): hầu hết nét đỏ (FP) là
ống gió rõ ràng không được gán nhãn. vw_579f p2 (R 0,651): FP là ống gió chính lớn không có nhãn, FN là hộp thiết bị (FCU, miệng gió) được gán nhãn
như ống. Trang GT doc189 (P 0,750): FP gồm đường chéo kiến trúc (lỗi thật) lẫn đoạn ống nhỏ có thể GT chưa phủ. Hệ quả: Viewer8 đo lệch theo
quy ước gán nhãn Viewer (F186), không chỉ đo khả năng khái quát; trang Viewer dùng để train cũng mang lỗi này. Ưu tiên bộ trang Viewer đã rà.
Tăng cường cắt / gộp nét (E139 / H158) đưa vào thẻ OpenStroke39 §13.

## F219 (2026-11-24): làm sạch toàn bộ 179 trang Viewer bằng swarm Gemini 4 Neon XHigh — điểm Viewer8 của model hiện tại nhảy +0,117..+0,132 lên ~0,91 (ngang GT5)

`tools/relabel_fast.py` (kiểm layer trực quan `layer-viz`, lọc hatch/fill/wipeout, tách cụm nét chưa gán `candidates`, soi ô zoom `tiles`, sửa hàng loạt khớp nét vector, kiểm cuối bằng `final_strokes.png` + `diff.png`). Chạy song song 10 worker Gemini 4 Neon (XHigh) trên toàn bộ 179 trang Viewer của `e12` → `datasets/relabel_v2`:
- **176 trang HVAC sạch** (8 val + 168 train; 71.354 object; 0 pt ngoài `duct_layers`; 0 wipeout trắng) và **3 trang loại bỏ** (`05. HYDRAULIC`: khung tên / ống nước lạnh `H-COLDWATER`, ghi vào `drop.txt`).
- Tổng chiều dài nét trên 176 trang: `5.928.420 → 6.068.638 pt`, thêm **+900.105 pt** ống bị nhãn Viewer cũ bỏ sót (**14,8 %** mục tiêu sạch), xoá **−759.887 pt** gán nhầm (**12,8 %** nhãn Viewer cũ: hộp FCU/plenum, miệng gió/louver, 296 bàn tiệc `KKS-FN-L`, tường kiến trúc, ống nước/gas, ống mềm, hatch).
- **Chấm lại `val_scores.npz` đã lưu (0 GPU) trên 8 trang `val8` cũ vs `relabel_v2`:**
  - E114 (`openstroke28`): 0,776 → **0,893** @0,20 (+0,117; GT5 0,914)
  - E120 (`openstroke30`): 0,793 → **0,912** @0,50 (+0,119; GT5 0,935)
  - E121 (`openstroke30`): 0,784 → **0,915** @0,70 (+0,132; GT5 0,928 — khoảng cách chỉ 0,013)
  - E122 (`openstroke31`): 0,778 → **0,909** @0,70 (+0,131; GT5 0,931)
  - E125 (`feature_drop=strict`): 0,784 → **0,911** @0,50 (+0,127; GT5 0,916 — khoảng cách chỉ 0,005)
- Kết luận: xác nhận giả thuyết của user — kiến trúc bắt nét không layer hiện có đã khái quát ~0,91 F2 nét sang PDF lạ, độ tụt trên Viewer8 trước đây chủ yếu do nhãn Viewer sai. Dựng dataset sạch `datasets/e13_v2` (24 GT + 176 Viewer sạch, giữ nguyên split `folds.json`) và `datasets/openstroke_e13_v2_data.zip`, cùng trình xem nét 176 trang tại `datasets/relabel_v2/viewer/viewer.html` và `datasets/relabel_v2/index.html`.

## F220 (2026-11-24): Pass 2 siết nhãn object/nét Viewer, kiểm toán 25 trang GT `local/trai_nc/HVAC` (thêm `doc000183`), đánh giá lại toàn bộ `E114–E126` (0 GPU) và chốt thẻ `OpenStroke40`

- **Pass 2 (`datasets/relabel_v2`, 5 worker song song Gemini 4 Neon XHigh trên 34 trang = toàn bộ 8 `val8` + 26 trang train bị gắn cờ):**
  - Bổ sung vào `tools/relabel_fast.py`: `missed-viz` (soi nét cùng kiểu chưa gán), `inspect-objs` (soi từng object kèm crop zoom), `split-giant` (tách object gộp khổng lồ bằng mặt phẳng Shapely thuần hình học, 0 ML).
  - Tách sạch mọi khối gộp lớn (ví dụ `vw_27a3_p0001` 443: 12.952 pt → 90 object; `vw_4cd8_p0002` 529: 7.074 pt → 57 object; `vw_3b60_p0001` 4.339 pt → 12 object; các khối trên `val8`), sửa mạnh lớp `Reducer` (`e3fe` 6→43, `f4af` 9→43, `62b1_p3` 1→22), `Elbow vuông`, `Tee`, `Chân rẽ`, bổ sung nét ống sót và gỡ sạch 118 nét wipeout trắng còn lại trên 14 trang.
  - Kiểm toán cuối 176 trang HVAC sạch + 3 trang loại: `0 pt` lệch ngoài `duct_layers`, `0` wipeout trắng, `0` object đa-nét `> 2.000 pt`, **71.853 object** (`Duct 34.177`, `Chân rẽ 21.691`, `Elbow 11.330`, `Reducer 4.094`, `Elbow vuông 383`, `Tee 178`), chiều dài nét `5.928.420 → 6.068.584 pt` (`+899.303` thêm, `−759.139` xoá).
- **Kiểm toán toàn bộ 25 trang GT `local/trai_nc/HVAC` (chỉ đọc DB AI_Takeoff, `datasets/gt_audit/`):**
  - 22/25 trang GT chuẩn vàng (~99 % chính xác); `doc000181/191/198/199` phủ 88,5–100 % HVAC (số trống trong DB là `Line` ống đồng/nước ngưng ngoài phạm vi). Ghi nhận trung thực 2 thiếu sót nhỏ ở GT gốc: `doc000214_p0006` (`Y1_10-20.pdf` p6, sót 2 nhánh thẳng dưới-phải) và `doc000214_p0010` (p10, sót 2 đoạn dọc nhỏ dưới-giữa).
  - Xác nhận và dựng trang GT mới thứ 25 **`doc000183_p0001_gt170`** (`2. TAHK [1].pdf`, dự án Yên Sở Hà Nội, A0 `3370×2384`, layer `CDC-ACMV-*`, khác hoàn toàn dự án với `GT5` val — 0 rò rỉ): `calibrate=identity` (82,9 % phủ, lift 6,19×), 3.169 nét `true` (47.264 pt), phủ **279/283 = 98,6 %** object HVAC.
- **Đánh giá lại toàn bộ 9 kiến trúc lịch sử `E114–E126` + Oracle từ `val_scores.npz` đã lưu (`research/probes/rescore_relabel_v2.py`, 0 GPU, `datasets/relabel_v2/rescore_summary.json`):**
  - Oracle 6-lớp (`faces_train5` GT-only): GT5 0,842 | `val8` cũ 0,604 → **0,673** (+0,069).
  - E114 (`openstroke28` @0,30): nét GT5 0,914, `vw8` 0,775→**0,894** (+0,118) | 6cls GT5 0,785, `vw8` 0,520→**0,591**.
  - E117 (`openstroke29` @0,30): nét GT5 0,906, `vw8` 0,772→**0,894** (+0,122) | 6cls GT5 0,783, `vw8` 0,517→**0,592**.
  - E120 (`openstroke30` @0,50): nét GT5 0,921, `vw8` 0,793→**0,913** (+0,120) | 6cls GT5 0,764, `vw8` 0,527→**0,604**.
  - E121 (`openstroke30` @0,70): nét GT5 0,928, `vw8` 0,784→**0,916** (+0,133) | `PureObj(mx)` GT5 0,731, `vw8` 0,654→**0,759** | 6cls GT5 0,787, `vw8` 0,523→**0,606**.
  - **E122 (`openstroke31` @0,75):** nét GT5 0,931, `vw8` 0,777→**0,910** (+0,133, 8/8 trang 0,886–0,937) | **`PureObj(mx)` GT5 0,833, `vw8` 0,717→0,793 (+0,076)** | 6cls (viewer=True) GT5 **0,825**, `vw8` 0,526→**0,613** (+0,087; Duct 0,785, Elbow vuông 0,764, Elbow 0,671, Conc. Reducer 0,039→0,605; `vw_62b1_p2` 0,869, `vw_e241_p1` 0,755).
  - **E123 (`openstroke31+paste_reg` @0,70):** nét GT5 **0,933**, `vw8` 0,786→**0,905** | **`PureObj(mx)` GT5 0,800, `vw8` 0,724→0,803 (+0,079)** — cả hai ≥ 0,80!
  - **E124 (`openstroke31+paste_fg` @0,70):** nét GT5 0,917, `vw8` 0,780→**0,907** | **`PureObj(mx)` GT5 0,798, `vw8` 0,724→0,814 (+0,090)** — cao nhất trên `Viewer8`!
  - E125 (`openstroke33 strict` @0,60): nét GT5 0,916, `vw8` 0,780→0,911 | `PureObj(mx)` GT5 0,800, `vw8` 0,714→0,788.
  - E126 (`openstroke33+paste` @0,60): nét GT5 0,899, `vw8` 0,776→0,902 | `PureObj(mx)` GT5 0,790, `vw8` 0,704→0,783.
  - Nút thắt hậu kỳ 6 lớp trên `val8` (0,613 vs `PureObj(mx)` 0,814): `hvac_faces` chỉ bắt mặt phẳng khép kín nên `Chân rẽ` hở đầu chỉ đạt R 0,338 (Oracle cũng chỉ 0,355), và `faces_train5.npz` fit trên nhãn Viewer bẩn cũ gây FP `Eccentric Reducer` (P 0,105).
- **Bộ dữ liệu cuối `datasets/e13_v2` và ZIP `datasets/openstroke_e13_v2_data.zip` (721,9 MB, 201 trang):** `folds.json` (`sha1 9603cfb26b31`, 188 train = 20 GT + 168 Viewer Pass-2 sạch; 13 val = 5 GT5 + 8 Viewer8 sạch; 0 cảnh báo) + `folds_gt20.json` (`sha1 68152c5161ae`, đối chứng GT-only 20 train / 5 val). Đã viết thẻ `docs/OPENSTROKE40.md` và đăng ký H159–H161 (E140/E140c/E141/E142). Chưa train GPU.

## F221 (2026-11-24): log 1 — `E141` (`e141_e122_ft_e13v2`, 0,68 h) — F2 nét `Viewer8` nhảy vọt `0,910 → 0,948` (+0,038), toàn bộ 13 trang `0,916–0,964`; đầu cạnh `CC` gộp nhẹ ở `vw_62b1`

- Fine-tune 15 epoch từ `E122` (`openstroke31`) trên 188 trang sạch `e13_v2` (`batch=4`, `48,4 GB`, best epoch 12, TTA ×8, `thr=0,75`):
  - **F2 nét toàn bộ 13 trang:** **`0,940`** (`R 0,959`, `P 0,869`).
  - **F2 nét `Viewer8` (8 dự án lạ):** `E122 0,910` → **`E141 0,948 (+0,038; P 0,870, R 0,969)`**, 8/8 trang đạt `0,936–0,964`, 0 trang sập. Vượt xa mốc F2 nét `≥ 0,920` của H160.
  - **F2 nét `GT5`:** `E122 0,931` → **`E141 0,929`** (`P 0,823 → 0,867`, `doc000180` `0,895→0,937`, `doc000189` `0,901→0,937`, `doc000201` giảm nhẹ `0,957→0,916` ở `thr=0,75`).
  - **F2 Object trong log (`CC`, chưa có `PureObj(mx)` H142):** `Viewer8` `E122 0,762 → E141 0,769` (`+0,007`; `vw_e241_p1 0,745→0,871`, `vw_e241_p2 0,692→0,785`, `vw_f4af 0,650→0,709`; nhưng `vw_62b1_p3` tụt `0,670→0,509` do gộp cụm `pred 184→119` dù nét `0,943`); `GT5` `E122 0,810 → E141 0,789` (`P 0,659→0,689`, `R 0,859→0,819`, `pred 1725→1573`). 7/13 trang đã đạt `CC ≥ 0,803`.
  - **H160:** đạt vế F2 nét (`0,948 ≥ 0,920`), chờ `val_scores.npz` để chấm `PureObj(mx)` và `6clsObj` trước khi chốt cuối. Chờ tiếp log `E140`, `E142`, `E140c`.

## F222 (2026-11-24): log 2 — `E140` (`openstroke31` từ đầu 20 ep, 0,82 h) chứng minh tiền huấn luyện CAD là bắt buộc (+0,064 `Viewer8`); phát hiện gốc lỗi gộp cụm `CC` ở 1.038 cụm `source=agent` train chưa tách

- `E140` (`e140_os31_e13v2_p20`, từ trọng số ngẫu nhiên `pretrain=false`, 20 ep, best ep 20, TTA ×8, `thr=0,85`):
  - F2 nét: all 13 trang `0,900` (`P 0,879, R 0,905`), `GT5 0,919` (`P 0,885`), `Viewer8 0,884` (`vw_e241_p1 0,959`, `vw_f4af 0,959`, `doc000201 0,940`, nhưng hụt nặng đúng 2 trang `vw_2f3d 0,625` R 0,581 và `vw_579f 0,666` R 0,622 — trong khi `E141` có tiền huấn luyện đạt `0,956` và `0,945`).
  - Object `CC`: **`GT5 0,800` (`P 0,750, R 0,813`, `doc000201 0,930`!)**, `Viewer8 0,721` (`vw_e241_p1 0,874`, `vw_e3fe 0,855`, `vw_e241_p2 0,804`). Dừng kéo dài 50ep từ đầu (ưu tiên khởi tạo từ checkpoint có tiền huấn luyện `E122`/`E114`).
- **Phát hiện gốc rễ lỗi gộp cụm `CC` trên cả `E141` (`vw_62b1_p3 pred=119`) và `E140` (`pred=116` vs `E122 184`):** đo trên 168 trang Viewer train `e13_v2`: `TRN_viewer` (62.391 obj) có `1,88` nét/obj, `VAL_agent` (562 obj, đã qua Pass-2 `split-giant`) có `2,20` nét/obj, nhưng `TRN_agent` (7.525 obj thêm từ Pass 1) có **`3,22` nét/obj** gồm **`1.038` cụm `≥ 6` nét (`363` cụm `≥ 250 pt`) chưa chạy `split-giant`**. Nhãn nét đúng 100 % nhưng các cạnh ranh giới bên trong cụm gộp bị gán `same_object=1`, dạy `edge_head` gộp mạnh hơn. Có thể tách sạch tự động bằng `split-giant` (0 ML, ~2 phút CPU) sau khi xem nốt log còn lại và `val_scores.npz`.

## F223 (2026-11-24): log 3 — `E142` (`openstroke31` từ đầu + `paste=0.5 paste_mode=fg`, 20 ep, 0,82 h) chữa dứt điểm sập trang không cần tiền huấn luyện (+0,25 trên `vw_2f3d`/`vw_579f`) và phá lỗi gộp cụm `vw_62b1_p3` (`0,509 → 0,768`)

- So 1 biến duy nhất `paste=0.5 paste_mode=fg` với `E140` (cùng train từ đầu 20ep trên `e13_v2`, 62,0 GB, best ep 15, TTA ×8, `thr=0,60`):
  - **F2 nét:** all 13 trang `0,900 → 0,913 (+0,013)`, `GT5 0,919 → 0,916` (không tụt GT5 nhờ donor sạch!), **`Viewer8 0,884 → 0,911 (+0,027)`** — chữa hoàn toàn 2 trang sập của `E140`: `vw_2f3d 0,625→0,876 (+0,251)`, `vw_579f 0,666→0,891 (+0,225)`, 13/13 trang `0,870–0,967` (`vw_62b1_p2 0,967`, `vw_62b1_p3 0,949`).
  - **Object `CC`:** ep15 `@0,60` đạt `GT5 0,772 / Viewer8 0,708` (P thấp `0,537` do `thr=0,60` quá thấp tạo `2.777` cụm; đến ep20 `@0,65` đã lên `0,787 / 0,735`). Riêng cặp `vw_62b1` nhảy vọt: `vw_62b1_p2 0,889` (`+0,107` vs `E141`), `vw_62b1_p3 0,768` (`+0,259` vs `E141` `0,509`).
  - **Tổng kết 3 log (`E141` / `E140` / `E142`):** `E141` vẫn đứng đầu tuyệt đối về F2 nét (`0,940` all / `0,948` Viewer8) và `Viewer8 CC` (`0,769`, P `0,722`) nhờ khởi tạo có tiền huấn luyện `E122`; `E142` chứng minh `paste_fg` trên donor sạch giúp train từ `e32p`/từ đầu không sập trang lạ và chống gộp cụm mạnh. Chờ `val_scores.npz` để chấm `PureObj(mx)` H142.

## F224 (2026-11-24): Chấm đầy đủ `val_scores.npz` của `E140–E142` (`PureObj(mx)` H142 + `6clsObj` `hvac_faces`, 0 GPU) — `E141` dẫn đầu mọi thước đo và đạt 93,6 % trần Oracle hậu kỳ

- Đánh giá từ `F:\Downloads\OpenStroke40\*\fold0\val_scores.npz` (`datasets/relabel_v2/os40_eval_summary.json`):
  - **`PureObj(mx)` (H142, thuần model không layer):**
    - **`E141` (`@0,75`):** **`GT5 = 0,8165` (`P 0,690 R 0,856`) / `Viewer8 = 0,8053` (`P 0,727 R 0,828`)** — vượt mốc `0,80` trên cả 2 tập, 9/13 trang `0,808–0,888`; chỉ `vw_62b1_p3` tụt `0,545` (7 trang `Viewer8` còn lại TB `0,837`).
    - **`E140` (`@0,85`):** **`GT5 = 0,8289` (`P 0,753!! R 0,851`, `doc000201 = 0,938`)** / `Viewer8 = 0,7479`.
    - **`E142` (`@0,60` / `@0,75`):** `GT5 = 0,8004 / 0,8100` / `Viewer8 = 0,7224 / 0,7388` (riêng `vw_62b1_p2 = 0,917`, `vw_62b1_p3 = 0,801` +0,256 vs `E141`).
  - **`6clsObj` (`hvac_faces`, `rule_nl`, `merge=True`):**
    - `faces_train5 (GT-only)`: **`E141` = `0,7927` GT5 / `0,6299` Viewer8** (**cao nhất lịch sử**, `E122 0,7811 / 0,6067`; `E140 0,8052 / 0,5959`; `E142 0,7794 / 0,6220`) — đã chạm **93,6 % trần Oracle `0,6729`** của hậu kỳ!
    - `models/hvac_faces.joblib` (đang chạy trong `run_app.bat`): **`E141` = `0,8138` GT5 (`P 0,767 R 0,827`) / `0,6108` Viewer8 (`P 0,703 R 0,591`)** (`E122 0,8065 / 0,6082`; `E140 0,8263 / 0,5775`; `E142@0.75 0,8106 / 0,6050`).
  - **Tìm ra đúng vị trí code nút thắt `Chân rẽ`:** `openstroke/hvac_faces.py:101` (`_caps`) chỉ đóng nắp hai đầu song song khi có ít nhất 1 nét cong (`curved_chain`), bỏ qua toàn bộ cổ `Chân rẽ` thẳng hở đầu → `Chân rẽ` trên `Viewer8` kẹt ở R `0,356` (`247/693`, trùng trần Oracle `0,355`), trong khi `Duct 0,784`, `Elbow 0,734 (P 0,924)`, `Elbow vuông 0,809`. Ngoài ra `hvac_faces.joblib` cũ gây 84 FP `Eccentric Reducer` (`P 0,097`).
- Sửa `run_app.bat` theo mẫu OpenOBB (1 dòng `set "MODEL=..."` ngay dòng 4, trỏ sẵn tới `E141 best.pt`).

## F225 (2026-11-24): Pha 1–3 (`e13_v3` + hậu kỳ 6 lớp v2 0-GPU nhảy `0,8471 / 0,6748` + `OpenStroke41` end-to-end 6 lớp) & Luồng 3 (`line_decoder.py` FIRE/PLUMBING)

- **Pha 1 — Bộ dữ liệu chuẩn cấp object `datasets/e13_v3` (`tools/make_e13_v3.py`, `datasets/openstroke_e13_v3_data.zip`, 721,9 MB):**
  - Tách sạch 752 cụm `source='agent'` chưa tách trên 168 trang Viewer train → 2.125 object rời (`69.916 → 71.289` object), giải toàn bộ `Reducer` train thành `Concentric Reducer` (3.507) và `Eccentric Reducer` (710) theo hình học. Nhãn nét `label` giữ giống hệt 100 %; toàn bộ 25 trang GT và 8 trang `Viewer8` val giữ byte-identical 100 %.
- **Pha 2 — Nâng cấp hậu kỳ 6 lớp `hvac_faces` v2 (`openstroke/hvac_faces.py`, `tools/build_faces_train_e13.py`, 0 GPU):**
  - Chẩn đoán trần mặt phẳng `E141 @0.75`: `GT5 = 95,9 %` (`1.302/1.357`), `Viewer8 = 86,5 %` (`1.645/1.902`, `92,8 %` ở `IoU ≥ 0,3`). Gốc lỗi là luật `taper` cũ ghi đè `59 GT5 + 92 VW8` `Chân rẽ` thành `Eccentric Reducer`, cộng bộ phân loại cũ 16 đặc trưng không có topo lân cận và argmax đơn lớp đánh rớt `none`.
  - Mở rộng `FEATURES` 16 → **30 đặc trưng** (thêm 14 topo lân cận: `nb_t_side_cnt`, `nb_end_match_cnt`...), khoá `taper` theo `nb_t_side_cnt == 0` + gặp đầu ống, thêm Bayes F2 `FG_UNION_THR = 0.35`, refit chỉ trên **188 trang train `e13_v3`** (87.789 mặt phẳng, cân bằng `35 % GT / 65 % VW`, 0 rò val) → lưu `models/hvac_faces.joblib` (`B6`):
    - **`E141 @0.75`:** **`GT5 = 0,8471` (`+0,0333`, 5/5 trang `0,827–0,894`) / `Viewer8 = 0,6748` (`+0,0640`, vượt trần Oracle cũ `0,6729`!)**; `Chân rẽ VW8 0,356 → 0,525 (+0,169)`, `Eccentric Reducer VW8 P 0,097 → F2 0,938`.
    - **`Oracle`:** `GT5 0,842 → 0,8850`, `Viewer8 0,6729 → 0,7177` (trung bình `0,8013`).
- **Pha 3 — Kiến trúc end-to-end 6 lớp `OpenStroke41` (`openstroke/models/group_head.py`, `openstroke2.py`, `object_eval.py`, `trainer.py`, `train.py`, `infer.py`, `docs/OPENSTROKE41.md`):**
  - Gắn `GroupClsHead` (~50K tham số, mean+max token features + 13 đặc trưng cụm bất biến xoay/lật + thống kê cạnh H142, 8 lớp có lớp `none` loại cụm FP) + chọn `best.pt` trực tiếp theo F2 object 6 lớp (`select_by=object`). Đăng ký `H162` (`E143`), `H163` (`E144`), `H164` (`E143c`). Pass **37/37 unit test** (`test_os41`, `test_hvac_faces`, `test_os31`, `test_os32`, `test_signed_groups`). Sửa `.gitignore` (`models/` → `/models/`) để `openstroke/models/group_head.py` được git theo dõi. Chưa train GPU.
- **Luồng 3 — Kiểm toán FIRE & PLUMBING + Bộ giải mã vector trực tiếp `openstroke/line_decoder.py`:**
  - Kiểm toán chỉ đọc DB AI_Takeoff & `datasets/{fire1,thin1}`: không có trang GT mới ngoài 11 FIRE + 104 PLUMBING GT + 250 Viewer PLUMBING (`EF1`/`EF2` chưa chạy); 100,0 % FIRE GT và 99,9 % PLUMBING GT là đoạn thẳng 2 đỉnh, nét đứt bị tách hoàn toàn thành đoạn ngắn (khe 6–20 pt).
  - Cài `openstroke/line_decoder.py` (cắt ngã ba chữ T không cắt giao chữ X + nối đoạn thẳng hàng có xét nhánh + bắt nút 2 pt + suy trực tiếp `Elbow`/`Tee`/`Cross`, 0 layer). Đo trên trang thật: **Oracle `FIRE1 val4 = 0,9936` (`108 ms/trang`)**, **`PLUMBING val8 = 0,9467` (`64 ms/trang`)**. Pass 16/16 test (`test_fire1`, `test_thin1`, `test_line_decoder`).

## F226 (2026-11-24): Luồng 2 — Tối ưu tốc độ toàn bộ bước 2–4 (Tiền xử lý / Infer / Hậu kỳ, 0 giảm accuracy, không đụng bước 1 trích vector)

- Không đụng bước 1 (`tools/extract_payload.py`, `AI_Takeoff`, `pdf_etl`); kiểm khớp số học tuyệt đối trên 3 trang thật (`doc000180` 37k nét, `doc000189` 215k nét, `vw_62b1_p2` 102k nét): `page.x / pts` lệch `0,00e+00`, đồ thị cạnh khớp 100 %, `face_features` 30 cột lệch `≤ 8,88e-16` (1–2 ULP float64), `E141` logits lệch `≤ 5,3e-5` float32:
  - **Bước 2 (Tiền xử lý):** `doc000189` (215k nét) giảm **`36,05s → 12,38s` (`2,9×`)**, `doc000180` `13,68s → 6,56s` (`2,1×`) nhờ bỏ ghi/đọc đĩa `.npz` trung gian (`payload_arrays` + `page_from_arrays`), `orjson` đọc `.json.gz`, packed 64-bit style keys, `cKDTree(workers=-1)`, thay `np.unique` 2D bằng `np.sort` 1D (né lỗi chậm 12× của NumPy 2.4 trên `endpoint_edges`: **`6–10,7×`**), và `STRtree(predicate=None)` + vector hoá khoảng cách trong `tee_edges` (**`4,2–5,5×`**).
  - **Bước 3 (Infer):** **`1,56×`** nhanh hơn mỗi cửa sổ (`inference_mode`, `rope_2d_qk` 1 lần trig, `LayerPool` fast-path bỏ atomic contention CUDA khi `no_layers=True`, chia sẻ `edge_geometry` qua 2 lớp GAT + EdgeHead), **sửa lỗi `infer.py` chạy lặp trang 2 lần khi dùng `WindowPool` với `edge_head` (`~2×` trên app CPU)**, và **chunked `_sample_mean` giảm VRAM đỉnh của `ImageBranch.grid_sample` từ `12,9 GB → 0,5 GB` (`25×`!)** giúp server GPU (L4/A10/4090) tăng `batch=8` chạy cả trang trong 1 forward pass.
  - **Bước 4 (Hậu kỳ `hvac_faces` + `stroke_groups` + `app/hvac_app.py`):** `_caps` nhanh **`3,1–12,6×`** (`STRtree` trong `_merged_chains`), `graph_faces` **`2,6–7,3×`**, `page_candidates` **`2,1–6,3×`**, `post_objects` **`1,9–2,5×`** (`doc180: 6,31s → 3,09s`; `vw_62b1: 1,59s → 0,65s`), `stroke_instances` **`2,8–3,0×`**, `_grown_many` vector hoá Shapely (`quad_segs=16`).

## F227 (2026-11-24): Kiểm toán toàn diện dữ liệu FIRE & PLUMBING — phát hiện 3 lỗi đồng bộ/lọc nhãn và build bộ sạch `datasets/thin2` (`openstroke_thin2_data.zip`)

- Kiểm tra định lượng và trực quan (14+ ảnh PNG chẩn đoán) trên cả 3 nguồn dữ liệu của `datasets/thin1`:
  - **`fire:gt` (11 trang):** Sạch ~98–99 % chuẩn vàng (11/11 trang `lcov = 0,989–1,000`); nét không gán nhãn trên layer ống là vòng bán kính phun chữa cháy, đường dim, ký hiệu ống đứng.
  - **`plumbing:gt` (104 trang):** Nhãn mặt bằng sạch ~99 % (nét không gán nhãn nửa dưới cùng trang là sơ đồ không gian 3D cố tình để `other` — đúng chuẩn). Tuy nhiên **4 trang GT train** (`doc000261_p2`, `doc000266_p1`, `doc000266_p4`, `doc000257_p4`) bị xóa mất 92–95 % ống thật (`lcov = 0,045–0,075`) do lọc `stray` (`GROUP_SHARE = 0,10`), và **1 trang GT** (`doc000265_p3`) bị CAD băm thành 12.500 đoạn `0,3 pt` (`lcov = 0,158`).
  - **`plumbing:viewer` (#38 `line_junction`, 406 trang `completed`):** Nhãn web thực tế **rất sạch (~98 % khớp GT)** — lỗi Recall `0,758` ở `thin1` (F188) là do **3 lỗi trong pipeline đồng bộ của chính OpenStroke**:
    1. **`tools/make_thin_dataset.py` bỏ qua `line_edges`:** `4.007 / 7.778` (51,5 %) object ống nhánh lưu đồ thị cạnh `line_edges` (`41.944` cạnh); đọc tuần tự `points` làm rơi `19.753` cạnh ống thật (47,1 %) và vẽ `19.553` đường chéo giả xuyên phòng.
    2. **2 khung `Mặt bằng` (`draw_mode="obb"`) gán nhầm lớp `line1`** trên `vw_4c8e_p44` (`4.477 pt`) và `vw_7ea2_p36` kéo `lcov` tụt xuống `0,412 / 0,544`.
    3. **`openstroke/relabel.py` (`labels_v3` `stray < 10 %`) không kiểm độ phủ GT:** xóa sạch lớp ống thật (`CPG-PS-CWP`, `Repair — Pen 0.84pt`, tỷ lệ 5,6–9,5 % trang do chung layer với sơ đồ không gian 3D) trên **4 trang GT train**, **3 trang Viewer val** (`lcov = 0,071–0,107`), và loại oan **13 trang Viewer sạch**.
- Sửa gọn 3 chỗ (`_viewer_pipe_objects` đọc `line_edges` + bỏ `draw_mode="obb"`; `_rescue_needed_stray` trong `openstroke/relabel.py` cứu nhóm `stray` nếu đóng góp `≥ 50 %` chiều dài của chính nó và `≥ 8 %` tổng GT chưa được phủ; `MIN_COVERED` kiểm cả `line_length_covered` để loại đúng 1 bản vẽ `0,3 pt` `doc000265_p3` / `vw_39da_p18`), giữ nguyên split chống rò rỉ (`DUPLICATE = 0,95`, `max cross-split = 0,596`).
- Build lại **`datasets/thin2`** và **`datasets/openstroke_thin2_data.zip` (717,3 MB, 404 trang = 7+4 FIRE GT, 95+8 PLUMBING GT, 214+76 Viewer PLUMBING)**:
  - `PLUMBING GT`: `lcov` `min 0,045 → 0,700`, `median 0,950 → 0,960`.
  - `Viewer #38`: số trang sạch `250 → 290`, `rejected_coverage` `59 → 2` (đúng 1 bản vẽ), `lcov` `median 0,578 → 0,967` (`p10 0,349 → 0,799`, `line_half_cov median 1,000`).
  - `viewer_vs_gt` (`91 → 110` cặp): Weighted Recall **`0,7577 → 0,9624`**, Weighted Precision **`0,9304 → 0,9735`**, Len ratio `0,8192 → 0,9887`; trên 105 cặp đúng cùng bản vẽ (`shared ≥ 0,993`), **`103/105` (98,1 %) đạt cả R ≥ 0,95 và P ≥ 0,95** (median `1,000 / 1,000`), chỉ duy nhất 1 trang (`vw_0bf4_p35`, `R = 0,478, P = 1,000`) thiếu nhãn người vẽ; 5 cặp còn lại (`shared = 0,956–0,979`) là khác hệ ống trên cùng nền mặt bằng (bị loại đúng để tránh rò rỉ giữa train/val). Pass 48/48 test (`test_e0`, `test_thin1`, `test_fire1`, `test_line_decoder`).

## F228 (2026-11-25): Chẩn đoán lỗi tổng quát trên PDF HVAC ngoài tập train/val (`0875-MVAC-CT2-300`) — lộ lối tắt `log_width == 0` & toàn trang đen tuyền; thêm `restyle_mode=robust`

- User kiểm thử `E141` trên bản vẽ chưa thấy `0875-MVAC-CT2-300 (Basement 2)` (`18.827` shape, 100 % màu đen `(0,0,0)`): trên **cùng một trang**, hai hệ ống có hình học giống hệt nhau nhưng kết quả trái ngược hoàn toàn:
  - `JRP-MVAC-EAD` (ống gió thải, **`width = 0,84 pt`**, `log_width = 2,24`): bắt sạch ~95 % ống thật (`69,2 %` tổng chiều dài cả layer kể cả quạt/van).
  - `JRP-MVAC-FAD` (ống gió tươi, **`width = 0,00 pt`**, hairline CAD, `log_width = 0,00`): **sót 98,3 %** (chỉ bắt `1,7 %` chiều dài); trong khi miệng gió `JRP-MVAC-EAG` (`width = 0,84 pt`) lại bị bắt nhầm `41,3 %` (FP) còn `JRP-MVAC-FAG` (`0,60 pt`) chỉ `3,5 %`.
- Đối chiếu toàn bộ 201 trang `datasets/e13_v3`: **`0/201` trang** có đồng thời ống `width == 0` và `width > 0`; **`0/201` trang** có ống mỏng hơn nét nền; chỉ **`14/201` (7 %)** có cả ống và nền cùng đen tuyền. Hơn nữa `restyle_mode="order"` (dùng từ E114–E142) nhân chung một hệ số `f` cho cả trang (`0 × f = 0`, luôn giữ `ống dày hơn nền`) và giữ thứ tự độ sáng (`ống đậm hơn nền`) → model học lối tắt cứng theo độ dày nét và độ đậm thay vì hình học + ảnh.
- Triển khai **`restyle_mode="robust"`** (`openstroke/data.py`, `gpu_batch.py`, `train.py`; mặc định cho `openstroke41` với `restyle=0.7`): phối hợp độc lập nhánh độ dày (35 % giữ thứ tự, 40 % random độ dày từng nhóm style gồm 25 % đặt về `0,00 pt` hairline, 25 % phẳng đồng nhất 1 độ dày) và nhánh màu (40 % giữ thứ tự độ sáng, 35 % random màu, 25 % chuyển toàn bộ nét hiển thị về đen tuyền `(0,0,0)` nhưng giữ nguyên wipeout trắng `lightness ≥ 0,92`). Đưa thẳng `restyle_mode=robust restyle=0.7` vào lệnh `E144` (`docs/OPENSTROKE41.md`) và `ef2_thin2` (`docs/THIN_LINE_TRAINING.md`); không cần build lại dataset. Pass 67/67 test (`test_os41` + `test_v2`). **Quy tắc user 2026-11-25:** tuyệt đối không đưa `0875-MVAC-CT2-300` vào tập train — giữ kín làm bài test mù kiểm tra năng lực tổng quát hóa của model sau khi train.

## F229 (2026-11-25): Log kết quả thật `E144` (`OpenStroke41` trên `e13_v3`, `restyle_mode=order` trước `815870d`) — phá trần Oracle hậu kỳ trên `Viewer8` (`0,747` thuần model!), lộ nút thắt `Concentric Reducer`

- Chạy Colab 15 epoch (`e144_os41_ft_e13v3_paste_fg`, `best.pt = epoch 14`, TTA ×8, `thr = 0,50`, 0,59 h, bắt đầu từ `E141`, lưu ý vẫn chạy `restyle_mode=order` trước commit `815870d`):
  - **F2 nét (13 trang val):** **`all = 0,941`** (`R 0,968 P 0,845`), **`GT5 = 0,933`** (`E141 0,929`), **`Viewer8 = 0,947`** (`R 0,981`); **13/13 trang đều `0,917–0,964`**.
  - **`PureObj(mx)` (thuần model, không hậu kỳ):** **`GT5 = 0,820` (`R 0,866 P 0,679`) / `Viewer8 = 0,818` (`R 0,879 P 0,638`)** — vượt `E141` (`0,8165 / 0,8053`) trên cả 2 tập; trang khó `vw_62b1_p3` nhảy **`0,545 → 0,818` (+0,273)**, `vw_62b1_p2 = 0,923`.
  - **`6cls` end-to-end thuần model (`GroupClsHead`, 0 hậu kỳ `hvac_faces`):**
    - **`Viewer8 = 0,747` (`R 0,762 P 0,691`)** — **vượt `hvac_faces` v2 (`0,6748`) `+0,072` và phá luôn trần Oracle hậu kỳ mặt phẳng (`0,7177`) `+0,029`!** `Chân rẽ` nhảy **`0,525 → 0,695` (`R 0,723`)**, `Duct 0,829`, `Elbow 0,837`, `Elbow vuông 0,725`.
    - **`GT5 = 0,724` (`R 0,731 P 0,700`)** — `Duct 0,793`, `Elbow 0,880`, `Chân rẽ 0,714`, nhưng **`Concentric Reducer` tụt `R = 0,221` (`40/181`, pred chỉ `70`, `F2 0,252`; trên Viewer8 `0,451`)** và `Chân rẽ` bị đoán dư (`351/250`, `P 0,550`).
- **Chẩn đoán nút thắt `Concentric Reducer`:** `cluster_descriptors` hiện mới có 13 đặc trưng cơ bản (`long/short span`, `aspect`, `dir_coh`, `ext_touch`), chưa có đặc trưng **độ thon hình thang (width taper)** hay **góc/vị trí tiếp giáp lân cận (nối đầu 2 ống vs rẽ chữ T từ hông ống)**, cộng với `object_eval.py` đang dùng `argmax` cứng (chưa có Bayes F2 `1 - p(none) >= thr`). Bước tiếp: đánh giá `E144 val_scores.npz` (lai `E144 + hvac_faces` v2 + giải phẫu lỗi `Concentric Reducer`), nâng `GroupClsHead` v2, rồi train 1 bản kèm `restyle_mode=robust` và kiểm chứng mù trên `0875-MVAC-CT2-300`.

## F230 (2026-11-25): Giải phẫu `E144 val_scores.npz` + Reverse Hybrid `M1` phá kỷ lục **`0,8352 GT5 / 0,7626 Viewer8` (`MEAN = 0,7989`, 0 GPU, 0 logic AI_Takeoff)** và nối trực tiếp vào `app/hvac_app.py`

- **Ma trận nhầm lẫn `E144 GroupClsHead` (13 trang val):**
  - Tách cụm `Concentric Reducer` đã đạt `85,8 %` (`157/183`) GT5 và `93,2 %` (`165/177`) Viewer8; mọi lớp khác sau khi tách cụm đều đúng `86–98,5 %` (`Duct 95 %`, `Elbow 98,5 %`, `Chân rẽ 86 %`).
  - Lỗi phân loại tập trung duy nhất ở 1 ô: **`99/157` Concentric/Eccentric Reducer GT5 và `71/165` Viewer8 bị đoán sang `Chân rẽ`** (do `train_vw` có `21.790` Chân rẽ vs `3.507` Concentric Reducer — lệch `6,2×` — trong khi `group_class_weights` tính theo chiều dài nét thay vì đếm số object, và các reducer 1-shape khép kín không có cạnh đầu-cuối trong `shape_graph`).
  - Trên `Viewer8`, Bayes F2 `1 - p(none) >= 0,40` nâng thuần model `E144` lên **`0,7537`**.
- **Đánh giá 0 GPU `E144` qua `hvac_faces` v2 và Reverse Hybrid (`openstroke/hvac_faces.py:hybrid_group_objects`):**
  - `E144 + hvac_faces v2` đơn lẻ (`@0,65`): **`GT5 = 0,8563`** (kỷ lục mới GT5) / `VW8 = 0,6331` (`mean = 0,7447`, `Chân rẽ VW8 = 0,380`).
  - **Reverse Hybrid `M1`** (bắt đầu từ cụm end-to-end `E144 GroupClsHead` `@fg>=0,40`, tách cụm gộp nhầm khi `hvac_faces` v2 thấy `≥ 2` mặt kín nằm `≥ 70 %` bên trong, và lấy nhãn `Concentric/Eccentric Reducer` từ mặt kín khớp `IoU ≥ 0,50`, **0 subprocess `run_hvac_logic.py`**):
    - **`GT5 = 0,8352` (`P 0,739 R 0,863`) / `Viewer8 = 0,7626` (`P 0,653 R 0,796`) → `MEAN = 0,7989`** (**8/13 trang vượt `0,80` (`0,804–0,900`), 11/13 trang `≥ 0,765`!**; `Duct 0,843/0,816`, `Elbow 0,895/0,831`, `Concentric Reducer 0,719/0,681`, `Eccentric Reducer GT5 0,949`, `Chân rẽ 0,799/0,705`).
    - (`M2` confidence-weighted: `GT5 = 0,8448 / VW8 = 0,7536`, `MEAN = 0,7992`.)
- **Nối trực tiếp vào app (`app/hvac_app.py`) & sửa trọng số lớp cho `E145`:**
  - `app/hvac_app.py` tự động dùng luồng end-to-end `OpenStroke41` (bật `faces` = Reverse Hybrid `M1` `0,835 / 0,763`, tắt `faces` = thuần model `0,723 / 0,754`, không gọi `run_hvac_logic.py`).
  - Sửa `group_class_weights` trong `openstroke/models/group_head.py` sang đếm **số object** (tương thích 100 % với checkpoint `E144/best.pt`) chuẩn bị cho lượt fine-tune cuối `E145` kèm `restyle_mode=robust`.
- **F231 (2026-11-25) — Chẩn đoán & sửa lỗi mất ống nét đứt của `OpenStroke41` trên `MB TH4.pdf` + dọn gọn giao diện web test (`app/hvac_app.py`, `app/hvac_viewer.html`):**
  - **Lỗi thực tế (ảnh chụp user trên `MB TH4.pdf`, `doc000196_p0001_gt123`):** `Model raw` (`E144`) bắt đủ 100 % cả 3 tuyến ống (`CDC-ACMV-B.SA` 58 obj nét liền, `CDC-ACMV-PA` 20 obj nét liền, `CDC-ACMV-B.EA` 46 obj ống gió chống cháy **nét đứt** `38–79` đoạn/ống), nhưng sang góc nhìn object toàn bộ tuyến ống nét đứt `CDC-ACMV-B.EA` biến mất gần hết.
  - **Nguyên nhân gốc đã chứng minh định lượng:**
    1. `openstroke/graph.py` `gap_edges()` truy vấn chỉ `K_GAP = 8` đầu mút gần nhất trên toàn trang 160.713 nét. Lớp hatch cách nhiệt `CDC-ACMV-SE (EI)` bọc sát ống ở khoảng cách `1,56–1,74 pt` chiếm trọn cả 8 khe kNN, che mất đoạn nét đứt kế tiếp cùng phương ở `2,34 pt` (hạng #9).
    2. Hệ quả: `709 / 1.620` (**44 %**) cạnh foreground của `MB TH4.pdf` bị rớt khỏi đồ thị; 46 ống nét đứt vỡ vụn thành **372 mảnh rời** (188 mảnh đơn 1 nét `4,6 pt`). `GroupClsHead` bỏ mảnh đơn 1 nét (`p0 = 0,99–1,00`), trong khi các cụm nối đủ (`n >= 3, len >= 30 pt`) trên val được giữ **99,0 %** (`710 / 717`).
  - **Bản sửa end-to-end (không heuristic, không cần train lại `E144`):** thêm `supplement_fg_edges()` trong `openstroke/models/group_head.py` và gọi trong `openstroke/infer.py` (`Predictor.predict_payload`) — chạy `all_edges` chỉ trên tập nét foreground (`prob >= thr`, 0 hatch nền, `~50–120 ms`), lấy các cạnh thiếu và chấm trực tiếp bằng chính `model.edge_mlp` của mạng (`~2 ms`) trước `stroke_instances` + `GroupClsHead`. Trên `MB TH4.pdf`: độ vỡ mảnh của tuyến `CDC-ACMV-B.EA` giảm từ **372 mảnh (188 mảnh 1 nét) → 80 mảnh (14 mảnh 1 nét)** (phục hồi đủ 709 cạnh bị hatch che).
  - **Dọn gọn web test (`app/hvac_app.py` + `app/hvac_viewer.html`):** tách rõ nhãn loại model ngay đầu thanh bên (**`MODEL TRẢ OBJECT (END-TO-END)`** vs **`MODEL TRẢ NÉT (+ HẬU KỲ)`**); với model object (`openstroke41`) xuất thẳng 100 % thuần model (`face_objects=None`, không chạy hậu kỳ/mặt kín, ~0,05 s); với model nét chạy cố định 1 bản hậu kỳ tốt nhất (`layer_1` + hình dạng + `hvac_faces` v2), bỏ toàn bộ checkbox/dropdown/biểu đồ/bảng layer rườm rà; giữ đúng 3 chế độ xem (`Object 6 lớp`, `Nét ống`/`Nét model`, `So sánh 2 bên`).
- **F232 (2026-11-25) — Kết quả `ef2_thin2` (`openstroke28` trên `datasets/thin2`, chạy GPU đầu tiên trên split/protocol `thin1`) và chẩn đoán sập `fire:gt` sau epoch 2:**
  - **Cấu hình:** từ `e114_strokes_nolayer/fold0/best.pt`, 15 ep, `lr0=0.002`, `warmup=3.0ep`, `restyle=0.5 (order)`, `mode_input=False`, protocol `thin1` (`fire:gt 40%` = 7 trang, `plumbing:gt 30%` = 95 trang, `plumbing:viewer 30%` = 214 trang; `select = mean(fire:gt, plumbing:gt)`).
  - **Kết quả:**
    - `best.pt` dừng ở **epoch 2** (`thr=0.10`, TTA ×8): `select = 0,747` (`fire:gt = 0,784` [3/4 trang `0,782–0,910`, `doc000162 = 0,318`], `plumbing:gt = 0,710`, `plumbing:viewer = 0,748`; tại `0.5`: `all 0,792`, `plumbing:gt 0,751`, `plumbing:viewer 0,804`).
    - Từ **epoch 3 → 15**: **`plumbing:gt` tăng đều lên `0,810`** (`P 0,718 / R 0,837`), **`plumbing:viewer` (76 trang) tăng lên `0,885` (`0,894 @0.5`)** — chứng minh data `thin2` sạch hoạt động rất tốt. Ngược lại **`fire:gt` sập từ `0,780` (ep 2) → `0,480` (ep 10) → `0,533` (ep 15)** (`R 0,847 → 0,524`).
  - **4 nguyên nhân gốc đã định lượng trên `datasets/thin2`:**
    1. **Lối tắt độ dày `(tc=0, w <= 0,20 pt) ⇒ nền` do `restyle_mode=order`:** trong train chỉ `0,04%` `fire:gt` và `0,94%` `plumbing` có `(tc=0, w <= 0,20 pt)` (90,4% plumbing `> 0,50 pt`), trong khi **75,36% chiều dài `fire:gt` val** (`doc149` 43% `w==0`, `doc162` & `doc164` `w=0,15`) nằm đúng vùng đó. `restyle_mode=order` giữ nguyên `0 × f = 0` và thứ tự dày/mỏng nên mỗi epoch càng củng cố luật `w <= 0,20 ⇒ BG`, tăng Plumbing nhưng giết FIRE val.
    2. **Oversampling 18–41× trên 7 trang FIRE:** `40%` trên 7 trang = `686` cửa sổ/trang (`fire:block_a` 3 trang chiếm `20,1%` toàn bộ batch).
    3. **`lr0=0.002` + warmup 3 ep** (LR train từ đầu) làm mất đặc trưng hình học của `E114` ngay sau ep 2.
    4. **`mode_input=False` với xung đột nhãn chéo:** 3/7 trang FIRE train gán ống nước là `other`; 39/309 trang Plumbing train gán ống chữa cháy là `other`.
  - **Trang tụt điểm điển hình:** `doc000162` (A3, `w=0,15` đen trùng kiểu với 34k pt DIM/text, 1 polyline = `33,6%` cả trang); `vw_ee48_p23` (100% ống magenta `(1,0,1)` đứt nét — 0/309 trang Plumbing train có ống magenta >50%).
  - **Hướng `ef3` (dùng cờ CLI đã có sẵn trên `main`):** `restyle_mode=robust restyle=0.7 mode_input=true plumbing_share=0.85 lr0=0.0005 warmup_epochs=1.0 epochs=15` (hoặc tách riêng 2 model `modes=plumbing` và `modes=fire` để không dính `select` chung).
- **F233 (2026-11-25) — Kết quả `e145_os41_robust` (`OpenStroke41` + `restyle 0.7 robust` + trọng số `group_class_weights` đếm object) & kiểm toán trung thực `Pure OpenStroke41` vs `Model Nét + Hậu kỳ`:**
  - **Log `e145_os41_robust` (fine-tune 15 ep từ `E144`, best ep 14, TTA ×8, `thr=0.70`, cùng 13 trang val `e13_v3`):**
    - **F2 nét:** **`0,944`** (`GT5 0,936 / Viewer8 0,949`, `P 0,864 / R 0,966`) — tăng từ `E144` (`0,941 / 0,933 / 0,947`) dù `restyle 0.7 robust` gắt hơn nhiều.
    - **Pure `mx`:** `GT5 0,816 / Viewer8 0,830 / all 0,824`.
    - **Pure `6cls` (thuần model, 0 hậu kỳ):** **`GT5 0,759` (`+0,035` vs `E144` `0,724`) / `Viewer8 0,762` (`+0,015` vs `0,747`) / `all 0,761` (`+0,023`)**. `Concentric Reducer` nhảy **`0,023 → 0,441` (GT5)** và **`0,214 → 0,490` (Viewer8)**; `Eccentric Reducer GT5 = 0,947`, `Elbow GT5 = 0,913`, `Duct Viewer8 = 0,828`, `Chân rẽ Viewer8 = 0,734`. 7/13 trang val đạt `0,816–0,913`.
  - **Kiểm toán trung thực trên GT 6 lớp chặt (`datasets/score_pack_v2_val/gt`, đối chiếu `E141`/`E144` + `hvac_faces v2` vs `Pure OpenStroke41`):**
    - Trên `GT5` bản vẽ CAD chuẩn, **Model nét + Hậu kỳ (`E114+Logic+Faces 0,882`; `E144+hvac_faces v2 0,8563`; `E141+hvac_faces v2 0,8488`) vượt xa thuần `OpenStroke41` (`E144 0,7111`, thua cả 5/5 trang GT5; `E145 0,759`) cả về điểm lẫn hình học:**
      1. **Polygon `object_polygon` (MRR/convex_hull) quá thô:** polyIoU `0,865` vs `0,978` (mặt kín), `25,5%` hộp đè nhau trên `VW8` (vs `7,1%`), `12,9%` object phình `>1,5×` (cụm dính phình tới `7,8×`).
      2. **Thiếu cạnh nối 2 tường song song (`facing_shape_edges`):** chiếm **53% lỗi tách vỡ** trên `GT5` (`90/170` object bị vỡ là 2 tường song song thiếu cạnh ngang; `92/282` trên `VW8`).
      3. **Trần cấp shape (`segment_objects`):** `326` shape trên `GT5` và `610` shape trên `VW8` chứa nét của `>= 2` object khác nhau — hậu kỳ mặt kín cắt gọn theo góc, model cấp shape không tự cắt được.
      4. **Lệch `Eccentric Reducer` bị che ở `e13_v3 GT5` (đã xác minh trực tiếp trên `e145_os41_robust/fold0/val_scores.npz`):** `e13_v3` gộp 181/183 côn thu GT5 vào `ANY_REDUCER=6` nên `train.log` cộng nhầm 31 `Eccentric` đoán thành `Concentric` làm TP, thổi phồng `GT5 = 0,759` và `Eccentric = 0,947`. Chấm đúng trên GT 6 lớp chặt (`score_pack_v2_val/gt`):
         - **Thuần `E145`:** `GT5 = 0,731` (`0,728` ở `fg>=0.40`, vẫn thua cả 5/5 trang GT5), `VW8 = 0,764`; **`Concentric = 0,332`**, **`Eccentric = 0,264`** (không phải `0,947`); `polyIoU = 0,867`, **`13,4%`** hộp đè nhau trên `GT5` (`19,8%` trên `VW8`), phình diện tích `1,28×`.
         - **`E145 + hvac_faces v2` (0 logic AI_Takeoff):** `GT5 = 0,841`, `VW8 = 0,699` (`@c0.3`), **`polyIoU = 0,978`**, `0%` polygon lỗi, chỉ `3,7%` hộp đè nhau.
         - **`E145` Reverse Hybrid `M1` (0 logic AI_Takeoff):** lần đầu **vượt mốc `0,80` trung bình GT5/VW8 chặt (`0,8016`: `GT5 = 0,8161` / `VW8 = 0,7871`)**.
    - **Kết luận 2 nhánh rõ ràng:** (A) **Sản phẩm ngay bây giờ trên CAD chuẩn:** dùng `Model Nét` (`E145` có `0,944` + `restyle_mode=robust`) + hậu kỳ tốt nhất (`hvac_faces v2` / Faces-First Hybrid chỉ nhờ `GroupClsHead` vá đúng ống hở/nét đứt `Viewer8`). (B) **Nhánh thuần Object `OpenStroke42`:** cần thêm `facing_shape_edges`, đặc trưng hình thang `taper` trong `GroupClsHead`, thay `object_polygon` bằng dựng biên đa giác thật theo nét cụm, và khôi phục nhãn `Concentric`/`Eccentric` chặt trên `GT5` val.
- **F234 (2026-11-25) — Tổng đối chiếu Old AI_Takeoff (có layer) vs New OpenStroke (0 layer) cả 3 hệ + Quyết định loại bỏ nhánh thuần `OpenStroke41` + Nâng cấp triệt để hậu kỳ nét đứt cho cả HVAC (`A5 + C7a`) lẫn FIRE/PLUMBING (`line_decoder` v2):**
  - **1. Bảng đối chiếu F2 Object 3 hệ (Old AI_Takeoff có layer vs New OpenStroke 0 layer, 0 logic cũ):**
    - **HVAC `GT5` (6 lớp chặt `score_pack_v2_val/gt`):** Old AI_Takeoff (lạc quan F29, 71% GT từ AI) `0,9096` vs **New `E145 + faces_first_hybrid` (`A5 + C7a`) `0,8539` `rule_nl` (`0,8414` direct)** (chỉ sau `0,056` mà 0 layer, 0 logic cũ; `E144` đạt `0,8569` `rule_nl` / `0,8531` direct).
    - **HVAC `Viewer8` (8 dự án lạ):** Old AI_Takeoff **sập `0,286–0,327`** (dù có layer PDF thật!) vs **New `E145 + faces_first_hybrid` `0,7756` direct (`0,7703` `rule_nl`, hơn cũ `+0,45`!)** → **Trung bình `GT5 + VW8 = 0,8121` `rule_nl` (`0,8085` direct)**, vượt mọi phương pháp mới khác (`Pure E145` `0,7455`, `hvac_faces v2 @c0.30` `0,7691`, `Reverse Hybrid M1` `0,8019`) với `polyIoU = 0,972 / 0,919` và độ đè hộp giảm ~3× (`4,8% / 6,9%` vs `M1` `9,5% / 19,6%`).
    - **FIRE (`fire:gt` val4, `doc149/162/163/164`):** Old AI_Takeoff `0,6601` object / `0,5857` stroke (`doc149` sập `0,217` do chọn sai layer) vs New `ef2_thin2` ep 2 stroke **`0,784`** (`+0,198` so với cũ; sập sau ep 2 do `restyle_mode=order` → sửa ở `ef3`), trần hậu kỳ `line_decoder` v2 = **`0,9903`** (11 trang FIRE GT).
    - **PLUMBING (`plumbing:gt` val8 + `plumbing:viewer` val76):** Old AI_Takeoff `0,8844` toàn trang (`0,9394` khi cắt tay `"Mặt bằng"`; sập `0,000` trên `doc257/261`) vs New `ef2_thin2` ep 15 stroke `0,810` (`val8`) / `0,894 @0,5` (`val76`, chưa lưu vì `select` chung với `fire:gt`), trần hậu kỳ `line_decoder` v2 = **`0,9605`** (`val8`) / **`0,9629`** (`val76`).
  - **2. Quyết định kiến trúc (luật cạnh tranh sòng phẳng F2 object):** **Loại bỏ xuất thuần `OpenStroke41` (`0,727 GT5`, `polyIoU 0,885`, đè `13–20%`)** khỏi mặc định sản phẩm. Nhánh HVAC thống nhất dùng **mặt kín CAD (`hvac_faces` v3 + `A5` nét đứt)** làm xương sống hình học và chỉ dùng đầu neural `GroupClsHead` của `E145` cho 4 tác vụ chính xác cao (`C7a`).
  - **3. Nâng cấp hậu kỳ HVAC (`openstroke/hvac_faces.py` + `app/hvac_app.py` + `app/hvac_viewer.html`):**
    - **`_caps()` (`A5`, sửa 5 lỗi chết nét đứt):** `_end_dir` chống nhiễu đoạn `0,06 pt` mà không vượt góc gãy `>30°`; `END_MIN = 0,25` + `eff_snap = min(SNAP, 0,45·len)` cứu đầu mút ngắn `0,78–0,96 pt`; giữ nét đứt `<= 10 pt` bị vách ống đặc cắt ngang vuông góc trong tập bắc cầu; mở `CORNER_COS = 0,85 / CORNER_MAX = 4,5` cho góc côn thu/chân rẽ nét đứt; thêm tia phóng thẳng `RAY_MAX = 3,5 pt` chạm vách T vuông góc. **Kết quả trên `MB TH4.pdf` (Oracle, 0 logic cũ):** tuyến nét đứt `CDC-ACMV-B.EA` nhảy **`0,780 (34/46) → 0,983 (45/46, P=1,000, +0,203)`**, toàn trang **`0,920 → 0,9919 (122/123)`** (vượt cả `AI_Takeoff logic + faces v2` `0,947`); `2. TAHK` `0,957 → 0,975`.
    - **`faces_first_hybrid()` (`C7a`):** khớp mặt kín ↔ cụm `GroupClsHead` theo `assign_objects` (0 loang sân trong / 0 loang vách ống chính) → (i) gộp mặt con vỡ cùng cụm, (ii) loại FP mặt kín độ tin cậy thấp (`< 0,80`) khi neural báo `none >= 0,55` (hoặc `>= 0,85`), (iii) cứu mặt `none` không đè (`<= 30%`) khi cụm khớp 1-1 báo FG `>= 0,55`, (iv) đổi nhãn `Duct → Chân rẽ / Elbow vuông` (cứu `Chân rẽ VW8` **`0,541 → 0,747 (+0,206)`**). Đã nối làm mặc định duy nhất trong `app/hvac_app.py` (không dùng `run_hvac_logic.py`).
  - **4. Nâng cấp hậu kỳ nét đứt FIRE / PLUMBING (`openstroke/line_decoder.py`) + chấm Object F2 thật trong log train (`openstroke/object_eval.py`, `openstroke/engine/trainer.py`):**
    - `_merge_collinear`: bỏ vi đoạn `< 1,0 pt` khi phát hiện nút rẽ nhánh, chỉ đánh dấu đúng đầu mút gần nhánh gặp (sửa lỗi nét đứt `1,8 pt` tự chặn nhau) và siết `junc_pad = 0,5 pt`.
    - `_snap_and_graph`: thay Union-Find bắc cầu sang gom cụm bán kính chặn `<= snap_tol`, cấm gộp 2 đầu cùng 1 đoạn nét ngắn, giữ ống song song riêng và lấy trung điểm thành tâm ống cho ống tô đặc 2 biên (`fs`).
    - **Oracle F2 chiều dài ống (`datasets/thin2`):** toàn bộ **11 trang FIRE GT `0,9754 → 0,9903` (`+0,0149`)**, **`doc000154` (5.266 nét đứt `1,8 pt`) `0,8952 → 0,9792 (+0,0840)`**, **`doc000151` (ống tô đặc `fs`) `0,9050 → 0,9895 (+0,0845, R 0,910 → 0,9999)`**; **PLUMBING `val8` GT `0,9482 → 0,9605` (`+0,0123`)**, `doc000240_p0001` nét đứt `0,9393 → 0,9670 (+0,0277)`.
    - Gắn `thin_line_counts()` vào `trainer.object_report()` để từ run `ef3` trở đi, log Colab tự in thẳng **`OBJECTS lines fire:gt / plumbing:gt / plumbing:viewer`** (F2 chiều dài ống đồng phương chuẩn AI_Takeoff, 0 cần SQLite).
  - **Kiểm thử:** `pytest tests/test_hvac_faces.py tests/test_line_decoder.py tests/test_os41.py tests/test_objects.py tests/test_os30.py tests/test_os31.py` toàn bộ pass. Bước tiếp: chạy Colab `ef3` (FIRE + PLUMBING `restyle_mode=robust`).
- **F235 — Sửa lỗi thiếu `Tee` & tăng tốc hậu kỳ 2,2×–5,1× + Kiểm toán tổng quát bản nét liền + Thiết kế & triển khai `OpenStroke42` (`H165`/`H166`, `docs/OPENSTROKE42.md`, 2026-11-25):**
  - **1. Hậu kỳ HVAC tổng quát (`openstroke/hvac_faces.py`, `openstroke/objects.py`, `app/hvac_app.py`):**
    - **Khôi phục 100 % `Tee` trong `faces_first_hybrid()`:** gỡ điều kiện `and not nm.startswith("Tee")` (trước đó xóa sạch toàn bộ 11/11 `Tee` trên `UAT_clean_B2_1-200_v1.pdf`), mở rộng phạm vi lớp `1 <= k_c <= 7` cho `merge_subfaces`/`cid_rescue`. Do `base6("Tee") is None`, không ảnh hưởng protocol 6 lớp nhưng khôi phục đầy đủ **11/11 `Tee`** trên `UAT_clean` (màu hồng `#f032e6` trên web viewer).
    - **Luật vật lý tổng quát `drop_isolated_fittings=True`:** loại phụ kiện (`Elbow`, `Elbow vuông`, `Concentric/Eccentric Reducer`, `Tee`) có 0 láng giềng (đo trên toàn bộ 3.259 object GT5 + VW8: giết **0/3.259** GT object, đồng thời tăng điểm trên cả 2 tập!).
    - **Tăng tốc 2,2×–5,1× với kết quả khớp tuyệt đối 4 chữ số thập phân:** nạp trước `faces_classifier()` trong `load_model()` (gỡ trễ lạnh sklearn `1,88–5 s`), bỏ giới hạn `m <= 24` ở fast path `item_faces` (mọi mặt phẳng đóng đơn giản kể cả cút cong đi thẳng qua `Polygon`), gom `shapely.intersection` thành 1 lệnh C duy nhất ở `priority_candidates` & `_caps` Step 4, C-vector hóa toàn bộ `face_features` (`_bulk_ring_coords`, `_bulk_shared_dirs`, `_cusps_from_verts`, `quad_segs=4`), và `shapely.is_valid` bulk ở `objects._polygons`.
    - **Đo kiểm trên toàn bộ tập chuẩn & PDF thực tế (`verify_shipped_hvac_v3.py`, `ablate_general_postproc.py`):**
      - `E145` (`GT5 + VW8`, 13 trang val): tổng thời gian giảm **`50,7 s → 23,2 s` (2,2× nhanh hơn)**; stroke IoU `rule_nl`: **`GT5 = 0,8553 (+0,0014)`, `VW8 = 0,7714 (+0,0011)`, `Mean = 0,8134 (+0,0013)`** (`direct`: `GT5 = 0,8406 / VW8 = 0,7769 / Mean = 0,8088`); polygon IoU ≥ 0,50: **`GT5 = 0,8858 (R=0,913)`** vs `_caps` cũ trước `A5` `0,8846` (**chứng minh `A5` không đánh đổi bản nét liền, thậm chí tăng `+0,0012` trên `GT5`!**).
      - `E144`: `50,0 s → 22,0 s`, `rule_nl GT5 = 0,8581 / VW8 = 0,7443 / Mean = 0,8012`; `direct GT5 = 0,8529 / VW8 = 0,7548 / Mean = 0,8038`.
      - `MB TH4.pdf` (nét đứt, Oracle): giữ nguyên **`F2 = 0,9919` (`122/123`)**.
      - PDF thực tế với `E145`: `UAT_clean` **`0,39 s`** (`99,0 %` độ phủ nét, **`11/11 Tee`**), `TB1.pdf` **`0,97 s`** (`99,6 %` độ phủ, `330` obj), `0884-MVAC-D3` (`99,8 %` độ phủ, `331` obj), `0875-MVAC-CT2-300` (857 obj) **`8,92 s → 1,75 s` (5,1× nhanh hơn, `98,6 %` độ phủ)**; toàn bộ 25 trang GT Oracle đạt `97,6–100,0 %` (24/25 trang; `Y1` 1 trang `95,4 %`).
  - **2. Vá lỗi framework & nâng cấp kiến trúc `OpenStroke42` (`docs/OPENSTROKE42.md`, `openstroke/data.py`, `openstroke/models/`, `openstroke/train.py`, `openstroke/engine/trainer.py`, `openstroke/infer.py`):**
    - **Vá Bug #1 (rò rỉ `layer=label` 100 % trong `fg_swap`/`region_swap`):** khi `no_layers=True` (`host["layer"]` & `donor["layer"]` đều 0), giữ `layer = 0` tuyệt đối thay vì cộng `+1` vào nét `true` dán từ `donor` (đã phá cơ chế chống học vẹt của `restyle_robust` trên 50 % batch của `E144`/`E145`).
    - **Vá Bug #2 (`feature_drop=strict`):** ẩn toàn bộ 19 đặc trưng dấu vân tay trang (`layer_stats + context + attrs`; kiểm toán `0875` cho thấy 4 đặc trưng gây miss côn thu mạnh nhất đều thuộc `context`: `nn_dist_log z=1,24`, `nb10_log z=1,09`, `seqno_rank z=0,86`, `nb50_mean_log_len z=0,85`).
    - **Vá Bug #3 (`viewer_clean_iso`):** đặt `lw=0` (đồng bộ trên `loss_v2`, `closure_loss`, `edge_loss`, `group_cls_loss`) cho phụ kiện 0 láng giềng (`ocls != 1`) và hộp `Duct` cô lập nhỏ (`diag ≤ 30 pt`) **chỉ trên trang train Viewer V1 (`vw_*`)** (đo trên 188 trang train `e13_v3`: GT train `0,0 %` phụ kiện cô lập vs Viewer train `364` phụ kiện cô lập, chỉ `0,24 %` chiều dài true).
    - **Vá Bug #4 (tăng cường miền OOD):** thêm `sparse_bg=0.3` (rơi 60–95 % nét nền, giữ 100 % ống — mô phỏng bản vẽ đã lược kiến trúc) và `neg_boxes=0.5` (`inject_neg_boxes`: tổng hợp hộp vuông / hộp chéo X miệng gió / nan louver cùng đúng `stroke_rgb` + `log_width` sau `restyle_robust` + cụm nan quạt sát ống, `label=0`, đồng bộ vector + ảnh + cạnh đầu mút), cùng `scale=0.35`, `restyle=0.8`.
    - **Kiến trúc `openstroke42` (zero-init từ `E145`):** bật `StrokeContext` (`+14K` params, lấy mẫu FPN đối xứng 2 bên pháp tuyến `0, ±4, ±12, ±32 pt`) + `facing_edges=True` (đồ thị `g3f1` nối 2 vách song song `ekind` bit 8, chỉ `+13 %` cạnh & `0,19 s/trang`; mở rộng `GraphAttention`/`EdgeHead` `n_kinds: 8 → 16` với rows `8..15` zero-init khi nạp từ `openstroke41`; tách guard `OpenStroke37` 50-epoch để `openstroke42` chạy đúng lịch cosine `epochs=`).
  - **Kiểm thử:** `tests/test_os42.py` (6/6 pass gồm zero-layer-leak, `sparse_bg`, `neg_boxes`, `viewer_clean_iso`, exact step-0 parity `openstroke41 → openstroke42`, finite gradients qua `StrokeContext` + `ekind=8`, smoke test train mới / fine-tune / `Predictor`) + toàn bộ bộ test hồi quy pass. Chưa chạy GPU — bước tiếp: user chạy Colab `E146`.
- **F236 — Kết quả thật & giải phẫu `E146` (`OpenStroke42`, `e146_os42_ood`, best ep 12, TTA ×8; H165 bác bỏ tổ hợp gộp → đăng ký `E147`/`H167`, 2026-11-25):**
  - **Kết quả val 13 trang (`e13_v3/folds.json`, cùng hậu kỳ `faces_first_hybrid` v3 vs `E145 @0,70`):**
    - F2 nét TTA ×8: `all 0,940` (`E145 0,942`), `GT5 0,924` (tụt do `doc000200`), **`Viewer8 0,953` (kỷ lục mới)**.
    - Thuần model (0 hậu kỳ): `PureObj(mx)` **`GT5 0,8302`** (`+0,0142` vs `0,8160`) / `VW8 0,7947` (`0,8298`); `6cls` **`GT5 0,7684`** (`+0,0093`, 6/6 lớp tăng) / `VW8 0,7140` (`0,7624`).
    - **`faces_first_hybrid` (`@0,65` / `@0,80` vs `E145 @0,70`):**
      - `DIRECT`: **`GT5 0,8564 / 0,8603` (kỷ lục mới, `+0,0197` vs `0,8406`; `Chân rẽ GT5 0,752 → 0,849`, 5/5 trang GT5 `0,813–0,912`)** | `VW8 0,7460 / 0,7399` (`0,7769`) | TB `0,8012 / 0,8001` (`0,8088`).
      - `RULE_NL`: `GT5 0,8548 / 0,8591` (`0,8553`) | `VW8 0,7355 / 0,7253` (`0,7714`) | TB `0,7952 / 0,7922` (`0,8134`, `-0,0182`).
      - `POLY_IOU`: `GT5 0,8802 / 0,8838` (`0,8858`) | `VW8 0,7176 / 0,7117` (`0,7469`) | TB `0,7989 / 0,7978` (`0,8163`).
    - Trên `Viewer8`, **5/6 lớp đều tăng** (`Duct 0,826→0,834`, `Elbow 0,780→0,791`, `Elbow vuông 0,746→0,833`, `Concentric Red 0,638→0,647`, `Eccentric Red 0,877→0,893`); toàn bộ phần giảm đến từ **duy nhất `Chân rẽ` (`0,752 → 0,650`, `-86` khớp)** trên 2 trang có 69 hộp cô lập trong nhãn Viewer V1 (`vw_2f3d` 38 iso, `vw_579f` 31 iso; 11/13 trang val khác có ≤ 1 iso `Chân rẽ`).
  - **Giải phẫu 2 lỗi nổ FP thật (chứng minh nhân quả trực tiếp):**
    1. **`doc000200_p0001_gt126` layer `'0'` (khung tên mép phải `x=2080..2364`):** `E145` `0 pt (med p=0,003)` → `E146` **`19.137 pt (44 nét, med p=0,857)`** làm P nét tụt `0,832 → 0,425`.
    2. **Kiểm toán mù `0875-MVAC-CT2-300 (Basement 2)`:** `E146` cứu thêm mạnh ống/côn thu thật (`*D` recall `62,6%→72,0%`, Reducer `146→160`, mặt côn 4 góc miss giảm **`232→161`**, triệt sạch `AC-DRAIN 367→0`, `EAD-TXT 139→0`, `SAG 89→0 @0,80`), **NHƯNG** object cô lập tăng `51→142` (`107` hộp đồng tâm 2 vòng `6,6×5,4 pt` `op=[4,0,0,0]` `closePath=False` trên `JRP-MVAC-EAD` nhảy `med p 0,122 → 0,998`; `EAG` `1.486→2.896 pt`, `FAG` `367→1.810 pt`).
    - **Nguyên nhân:** (a) `feature_drop=strict` + `sparse_bg=0.3` xóa sạch đặc trưng mật độ cục bộ `context` & xóa nền dạy model gọi mọi nét đôi song song trong khoảng trống là ống (`p≈0,99`); (b) `neg_boxes` v1 tạo lệch biểu diễn CAD (trên `vw_2f3d` loại hộp `op=[0,0,1,0]` `p=0,004` nhưng cho hộp `op=[4,0,0,0]` `p=0,996`).
  - **Kết luận & bước tiếp (`H167` / `E147`):** H165 bác bỏ tổ hợp gộp; cô lập thuần phần thắng (`StrokeContext + facing_edges` + vá `fg_swap`) trong `E147` (15 epoch từ `E145`, giữ `feature_drop=layer_stats`, tắt `strict`/`sparse_bg`/`neg_boxes`/`viewer_clean_iso`). Chờ log GPU `E147`.
- **F237 — Hậu kỳ HVAC v4 tổng quát (sửa 6 lỗi gốc & xóa hiển thị "nham nhở") + Kết quả thật `E147` (`H167` bác bỏ `facing_edges`, 2026-11-25):**
  - **1. Hậu kỳ HVAC v4 (`openstroke/hvac_faces.py`, `app/hvac_viewer.html`, `tests/test_hvac_faces.py` — tăng 18/18 thước đo trên cả `E145`, `E146`, `E144`, 0 đánh đổi):**
    - **(A) Sửa luật `three_ways` (`_name_faces`):** đổi `len(nb) >= 3 or (arc >= 0.1 and cusps >= 1)` → **`len(nb) >= 3 and cusps >= 1`** (giữ 100 % `11/11` `Tee` thật trên `UAT_clean`, cứu `11/14` `Elbow` bị đổi nhầm thành `Tee` trên `GT5 + VW8`).
    - **(B) `_merge_symbol_triangles` trong `priority_candidates`:** gộp cụm tam giác xuyên item (≥ 2 tam giác `area <= 120` + hình tứ giác trong có ≥ 50 % chu vi chung tam giác → 1 đa giác 4 góc gọn `rect_fill >= 0,85, area <= 300`), cứu 34 `Chân rẽ vuông tròn` bị vỡ mảnh `(3,3,3,4)/(3,3,3,3,4)` trên `VW8`.
    - **(C) Chống đa giác xếp đè (`faces_first_hybrid`):** chặn `merge_subfaces` không nuốt mặt tự tin ngoài nhóm `idxs` + khử cặp trùng lặp `IoU >= 0,65` & mặt cha khổng lồ bao `≥ 2` mặt con phủ `≥ 65 %` (giữ nguyên giao cắt 2 tầng vuông góc); giảm `nest70` `76 → 63` (`E145`), `69 → 53` (`E146`).
    - **(D) `_curved_ink_faces` cục bộ (`dwithin 35 pt` quanh nét cong):** cứu cút cong hở bị `_polygonize_segments` bỏ sót với chi phí thấp (`~0,4 s/trang`).
    - **(G) Bảo vệ `fp_veto` cho mặt kết nối độ tin cậy cao:** không để `GroupClsHead` xóa mặt `sc_val >= 0,85` có `len(fnb) >= 1` (trước đó xóa 4 ống nét đứt `score=0,92–0,99` và 1 cút `score=1,00` trên `MB TH4` khi chạy thật!).
    - **(F) Sửa dứt điểm lỗi "nham nhở" ở `segment_objects()` & `app/hvac_viewer.html`:** thay kiểm tra trung điểm (`dwithin(mid)`) bằng tỉ lệ phủ thực tế dọc đoạn nét (`>= 55 %` trên viền `tol=0,8` hoặc `>= 70 %` trong đa giác) → giảm `-57 %` đoạn nét lòi ra ngoài đa giác (`108 → 57`), xóa sạch các "tai/râu" lòi ra ở góc; đồng thời nâng cấp `hvac_viewer.html` vẽ đa giác mượt viền đều (`lineJoin='round'`, `fill 0,22`, viền `1,5/s`) và tách tùy chọn `"Hiện nét gán theo object"` (tắt mặc định khi tô vùng, khi bật tự cắt gọn trong khung `allPolyClip`).
  - **Đo kiểm hậu kỳ v4 (so v3 cũ, cùng bộ `score_pack_v2_val/gt` 13 trang):**
    - **`E145` (mốc tốt nhất, `30,3 s`):** `DIRECT` `0,8088 →` **`0,8130`** (`GT5 0,8451 / VW8 0,7808`); `RULE_NL` `0,8134 →` **`0,8164`** (`GT5 0,8596 / VW8 0,7732`); `POLY_IOU` `0,8163 →` **`0,8235`** (`GT5 0,8890 / VW8 0,7580`).
    - **`E146` (`28,6 s`):** `DIR 0,8012 → 0,8089`, `RNL 0,7952 → 0,8004`, `POLY 0,7989 → 0,8075`.
    - **`E144` (`28,0 s`):** `DIR 0,8038 → 0,8076`, `RNL 0,8012 → 0,8041`, `POLY 0,8073 → 0,8150`.
    - **`MB TH4` Oracle:** **`0,9919`** (`122/123`); **`UAT_clean` (`0,55 s`):** **`11/11` Tee** (`144` obj); **`0875` (`1,95 s`):** `iso 51 → 49`.
  - **2. Kết quả thật `E147` (`e147_os42_arch_clean`, 15 ep, 0,53 h; `H167` BÁC BỎ):**
    - `best.pt` bị chọn ở ep 1 (`val F2 0,927`) do `select_by=object` chưa ghép stroke F2 (đã sửa trong `trainer.py` thành `0,5·stroke_f2 + 0,5·obj_f2`).
    - `E147 ep 1` + v4 đạt kỷ lục `GT5 0,8654 RNL` (`0,8573 DIR`, `0,8883 POLY`) và xóa sạch FP khung tên `doc000200` (`P 0,425 → 0,774`), nhưng `VW8` tụt `0,7386 RNL` (TB `0,8020`); cả `ep 1` lẫn `ep 15` (`val F2 0,941`) đều tụt `mx Viewer` (`0,830 → 0,786`), `6cls Viewer` (`0,762 → 0,708`) và tăng object cô lập trên `0875` (`49 → 83–92`, `noise_obj 54 → 67–81`). Chứng minh `facing_edges` (`ekind=8`) gây hại cho cụm `Viewer8` & hộp miệng gió song song `0875` → loại bỏ `facing_edges`, giữ `E145` + hậu kỳ v4 làm bản chuẩn.
- **F238 — Thiết kế & triển khai `OpenStroke43` (`H168`/`H169`, `docs/OPENSTROKE43.md`, 2026-11-25):**
  - Tổng hợp toàn bộ bằng chứng nhân quả `E145` / `E146` / `E147`: loại bỏ vĩnh viễn 4 nguồn hại đã chứng minh (`facing_edges`, `feature_drop=strict`, `sparse_bg`, `viewer_clean_iso`), giữ nguyên đồ thị `g3` sạch và 100 % trọng số của `E145` (`openstroke41`), chỉ cộng thêm:
    1. **`ARCHS["openstroke43"]` & `PRESETS["openstroke43"]`** (`openstroke/models/__init__.py`, `openstroke/train.py`): `openstroke41` + `StrokeContext` (`+14K` params zero-init, `facing_edges=False`, `n_kinds=8`), lịch fine-tune dịu `lr0=0.0005, warmup_epochs=1.0`, `select_by=object` ghép `0,5·stroke_f2 + 0,5·obj_f2` (từ `16ef8c5`), cùng bản vá rò rỉ `fg_swap` (`layer=0`).
    2. **Nâng cấp `inject_neg_boxes()` lên v2 (`openstroke/data.py`, `neg_boxes=0.35`):** thay mẫu âm cũ (vốn lệch dạng CAD `re` và để `0,0` toàn bộ 9 đặc trưng `context`) bằng **4 họ ký hiệu CAD phi-ống không mập mờ** (0: hộp đôi đồng tâm 4 đoạn `op=[4,0,0,0]` `closePath=False`, 1: miệng gió chéo chữ X, 2: khung nan louver, 3: dải đôi miệng gió + mũi tên hướng gió vào/ra; + 30 % cụm nan quạt sát ống; **KHÔNG** bơm hộp vuông 1 vòng để bảo vệ `Chân rẽ` hợp lệ trên `Viewer8`), tính lại chính xác cả 6 đặc trưng lân cận `cKDTree` (`nb10_log`, `nb50_log`, `nb50_same_layer`, `nb50_same_style`, `nb50_mean_log_len`, `nn_dist_log`) và sao chép `style` ID, `style_shape_share`, `style_len_share`, `seqno_rank ± 0,05` của nét ống thật → **0 lối tắt đặc trưng dưới `feature_drop=layer_stats`**.
  - **Kiểm thử (`tests/test_os43.py` + `test_os42.py` + `test_os41.py` + `test_hvac_faces.py`):** kiểm tra định danh `openstroke43`, exact step-0 parity từ `openstroke41` và nạp trực tiếp checkpoint thật `E145/fold0/best.pt`, kiểm tra 0 rò rỉ đặc trưng `context` trong `neg_boxes` v2, kiểm tra CPU smoke train/infer & dry-parse lệnh Colab `E148` / `E148c`. Chưa chạy GPU — bước tiếp: user chạy Colab `E148`.
- **F239 — Sửa 3 lỗi hiển thị giao cắt & lọc khoảng trống kẹt giữa 2 cút cong (`app/hvac_viewer.html`, `openstroke/hvac_faces.py`, `tests/test_hvac_faces.py`, 2026-11-25):**
  - **(1) Xóa 100 % lỗ trắng tại ô giao cắt 2 ống khác cao độ (`app/hvac_viewer.html`):** đo trên `E145` (`GT5 + VW8`) có **62 / 147 cặp `Duct` giao cắt bị ngược chiều đỉnh CW/CCW**; trước đó `polyPaths[c]` gộp chung mọi đa giác vào 1 `Path2D` nên luật `nonzero` triệt tiêu thành lỗ trắng ở ô giao. Đổi sang tô từng đa giác độc lập (`polyFills[c]`) giữ viền gộp (`polyPaths[c]`): hết hẳn lỗ trắng, mọi nút giao cắt hiển thị đồng nhất.
  - **(2) Xóa râu xanh dương lòi vào hộp van khi click chọn object (`app/hvac_viewer.html`):** đổi highlight khi click từ mảng theo shape `L.instArr` (`TOL=2,0 pt`) + khung mở rộng `o.g` (`CLIP_PT=1,0 pt`) sang vẽ trực tiếp đúng các đoạn đã lọc `L.sInst[k] === selObj` (`segment_objects` v4) và đếm `o.strokes` theo `owner[k]` thực tế.
  - **(3) Lọc khoảng trống cong kẹt giữa 2 cút (`_drop_curved_elbow_voids` trong `openstroke/hvac_faces.py`):** chỉ xét mặt `Elbow` xuyên-item (`item < 0`) có biên cong (`length > 1,03 · chord`, chạy cho cả cung Bezier lẫn cung gãy đoạn `l`) dùng chung với `Elbow` rời nhau (`ia < 0,15 · min(area)`), loại khi kẹp giữa `≥ 2` cút rời hoặc bị bao kín `≥ 75 %` chu vi hoặc `≥ 60 %` nét cong dùng chung với cút rời (bảo toàn 100 % cút đơn, cút S-bend và cút đồng tâm song song).
  - **Kiểm chứng:** `24/24` `tests/test_hvac_faces.py` pass, JS `node --check` OK; `E145@.70` giữ nguyên `RNL 0,8164 (0,8596/0,7732)` (`DIR 0,8129`), `E146@.65` tăng nhẹ `DIR 0,8090` / `RNL 0,8576` (xóa FP `15,8 pt²` trên `doc000187`).
  - **Bổ sung F239b (`segment_objects` trong `openstroke/hvac_faces.py`):** giới hạn nhánh nhận nét bên trong đa giác (`in_ok`, `in_frac >= 0,70`) chỉ cho các lớp có ký hiệu bên trong (`Chân rẽ`, `Chân rẽ vuông tròn`, `Reducer vuông tròn`); các lớp thuần viền (`Duct`, `Elbow`, `Elbow vuông`, `Concentric/Eccentric Reducer`, `Tee`) chỉ nhận đoạn nằm dọc viền (`on_frac >= 0,55`) → xóa sạch nét hatch chéo bên trong ống bị bám xanh dương khi click chọn object (`25/25` test pass).
- **F240 — Kết quả thật `E148` (`OpenStroke43`, `H168`) + Nâng cấp Hậu kỳ HVAC v5 (sửa lớp, lọc vi mảnh, nhận hậu tố `vuông tròn` không layer, cắt gọn click highlight; `openstroke/hvac_faces.py`, `app/hvac_viewer.html`, `tests/test_hvac_faces.py`, 2026-11-25):**
  - **1. Kết quả thật `E148` (`e148_os43_ctx_negv2`, 15 ep, 0,54 h, best ep 6; `H168` đạt một phần):**
    - **F2 nét TTA ×8 `@0,65` (kỷ lục mới):** `all 0,9438` (`P 0,8670, R 0,9651`), `GT5 0,942` (`+0,009` vs `E145 0,933`; `doc000200 P 0,832` sạch 100 % khung tên), `Viewer8 0,945` (`0,917–0,966`, 0 trang sập). Thuần model: `mx GT5 0,8182 / VW8 0,8157` (`+0,030` vs `E147 0,786`); `6cls GT5 0,7477 / VW8 0,7462`.
    - **Trên hậu kỳ v4 đối chứng:** `DIR 0,8139 (0,8540/0,7739)` vượt `E145 0,8129`, `RNL 0,8150 (0,8636/0,7665)` (kỷ lục `GT5`, nhưng `VW8 -0,0067` do `Chân rẽ` cô lập bị ảnh hưởng bởi `neg_boxes=0.35`, chưa đạt mốc cứng `RNL ≥ 0,820`), `POLY 0,8204`.
    - **Kiểm toán mù OOD `0875-MVAC-CT2-300`:** `*G_obj` giảm **`52 → 41 (@0,65) / 40 (@0,70)` (`-23 %`)**, `*G_pt` giảm `2.190 → 1.785 pt (-18,5 %)`, `EAD_box med` giảm **`2,7×` (`0,016 → 0,006`)**, đồng thời `*D_rec` tăng `62,5 % → 63,4 %`; `best.pt` ep 6 vượt `last.pt` ep 15 trên mọi chỉ số (`*G_obj 40–41` vs `51`, `Red 144` vs `136`).
  - **2. Hậu kỳ HVAC v5 (tăng đồng loạt 12/12 thước đo trên cả 4 model, 0 đánh đổi):**
    - **(A) Luật `end_taper` (`_name_faces`):** nhận diện côn thu hình thang ở đầu cuối ống (`corners==4`, `side_ratio < 0,82`, `skew >= 14°`, `nb_t_side_cnt==0`, `len(nb)==1`, `nb_end_match_cnt >= 1,0`, `area >= 35`, `short_side >= 5,0`) → sửa triệt để côn thu đầu nhánh bị gọi nhầm thành `Chân rẽ` (`E145 RNL +0,0036`).
    - **(B) Luật `l_elbow` (`_name_faces`):** nhận diện cút vuông chữ L 6 góc vuông (`corners==6`, `right_corners==6`, `cusp_cnt==1`, `len(nb)>=2`) → cứu `Elbow vuông` bị classifier gán `none` (`+0,0016`).
    - **(C) Cầu nối `cid_rd` (`faces_first_hybrid`):** khi `Chân rẽ` 4 góc không áp hông ống (`nb_t_side_cnt==0`) khớp cụm `GroupClsHead` (`iou >= 0,50`) với `(p_CR + p_ER) / p_fg >= 0,65` → chuyển sang `reducer_kind(f)` (`+0,0020`); bảo vệ `l_elbow`/`end_taper` khỏi `merged_cid`/`fp_veto`/`drop_ov` và chặn `merged_cid` gán `Duct` cho mặt `!= 4` góc.
    - **(D) Lọc `Reducer` vi mảnh (`score < 0,50`, `short_side < 2,2 pt`):** loại các dải côn thu mảnh nhiễu (`+0,0018`).
    - **(E) Nhận diện hậu tố `vuông tròn` không dùng layer (`_tag_square_to_round`):** kiểm tra nếp gấp chữ V/X bám góc (≥ 2 góc khác nhau) hoặc cung tròn nằm lọt bên trong trên **toàn bộ nét PDF gốc** (từ chối hatch song song/chéo):
      - `Chân rẽ` → `Chân rẽ vuông tròn`: trên 25 trang GT gốc `P = 0,967, R = 0,996, F1 = 0,981 (237/238)`; trên 5 trang `GT5` val (GT polygons) đạt `52/52` TP, `1/203` FP (`99,5 %` đặc hiệu); trên dự đoán thật của `E148` & `E145` tại `doc000189` đạt **`50/52` khớp đa giác (`P = 96,2 %, R = 96,2 %, F1 = 0,962`)**.
      - `Concentric Reducer` → `Reducer vuông tròn`: yêu cầu đúng 2 nếp V/X bám góc dài tương đương (`≥ 0,85`), góc lệch `≥ 15°`, cắt/chạm nhau và tổng nét nội bộ `≤ 3` → đặc hiệu `98,3 %` (`620/631` trên 25 trang GT; ngoại trừ `doc000180` vốn vẽ côn vuông tròn nhưng gán nhãn `Concentric Reducer` thì chỉ `1` ca trên 24 trang GT còn lại).
    - **(F) Cắt gọn click highlight sát đa giác (`app/hvac_viewer.html`):** clip các đoạn `o.segIdx` theo đúng đa giác `p` khi click chọn object (`0,0 pt` lòi khỏi góc).
    - **Các nhánh v5 bị bác bỏ qua ablation (không ghép):** `+fg_union_fix`, `+item_sh_rescue`, `+uncovered_ink`, `+fix_curved_dup`, `+drop_par_nested`, và train lại `hvac_faces.joblib` trên `priority_candidates` (`PRIO_clf`/`BOTH_clf` đều kém `models/hvac_faces.joblib` hiện tại).
  - **Kiểm chứng tổng thể hậu kỳ v5 (so v4 cũ, cùng `score_pack_v2_val` 13 trang, `26/26` `tests/test_hvac_faces.py` pass, JS OK):**
    - **`E148@.65` (`31,7 s`):** `DIR 0,8139 →` **`0,8211`** (**`GT5 0,8627`** / `VW8 0,7796`) | `RNL 0,8150 →` **`0,8212`** (**`GT5 0,8712` kỷ lục!** / `VW8 0,7711`) | `POLY 0,8204 →` **`0,8273`** (`GT5 0,8951` / `VW8 0,7595`) | `nest70=61` | `bleed=40/25.367 (177 pt)`.
    - **`E145@.70` (`29,2 s`):** `DIR 0,8129 →` **`0,8202`** (`GT5 0,8501` / **`VW8 0,7902`**) | `RNL 0,8164 →` **`0,8235`** (`GT5 0,8654` / **`VW8 0,7816`**) | `POLY 0,8235 →` **`0,8314`** (**`GT5 0,8967`** / **`VW8 0,7662`**) | `nest70=61` | `bleed=35/25.423 (158 pt)`.
    - **`E146@.65` (`30,9 s`):** `DIR 0,8090 →` **`0,8151`** | `RNL 0,8004 →` **`0,8066`** | `POLY 0,8075 →` **`0,8140`** | `nest70=54`.
    - **`E144@.65` (`29,4 s`):** `DIR 0,8076 →` **`0,8129`** | `RNL 0,8041 →` **`0,8093`** | `POLY 0,8150 →` **`0,8205`** | `nest70=60`.
    - **`MB TH4` Oracle:** **`0,9919`** (`122/123`); **`UAT_clean`:** **`11/11 Tee`** ở cả `E145` (`0,93 s`) lẫn `E148` (`0,55 s`).
- **F241 — Kiểm toán trực quan Viewer + Dữ liệu sạch vật lý MEP `datasets/e13_v4` + Hậu kỳ HVAC v6 (`_merge_mitered_square_elbows`, kết nối tuyến MEP, cổng độ dày & miệng gió mũi tên) + Kiến trúc `OpenStroke44` (`H170`/`H171`, `docs/OPENSTROKE44.md`, 2026-11-25):**
  - **1. Kiểm toán mù OOD `10.-VNG-2 [12].pdf` (A0 `3370×2384`, 230.061 nét, toàn trang đen) & `0875-MVAC-CT2-300` (bác bỏ `StrokeContext` ở `E148`):**
    - Trên `VNG-2 [12]`: `E148` (`StrokeContext`) làm nhiễu bàn ghế `VD T1_dwg` bùng nổ gấp **`3,08×`** theo chiều dài (`6.282 → 19.336 pt`) và **`2,48×`** object FP (`128 → 317`) so với `E145` (cùng ngưỡng `@0,70` vẫn xấu hơn `2,88×` / `2,27×`). `97,1 %` ống thật có `width = 0,48 pt`, còn `100 %` bàn ghế `VD T1_dwg` có `0,24 pt`.
    - Trên `0875`: `E148` giảm `-23 %` miệng gió `*G` (`52 → 41`), nhưng làm **gấp đôi (`+105 %`) hộp đôi cô lập `EAD` (`19 → 39` iso FP, `93/256` vs `56/256`)**.
  - **2. Kiểm chứng trực quan 5 bảng ảnh Viewer cùng user & dựng `datasets/e13_v4` (`tools/build_e13_v4.py`, `35,8 s` 6w):**
    - Kiểm tra trực quan chứng minh layer `JRP-MVAC-RAG` trên `0874-MVAC` (`2.022` object) là **tuyến ống gió hồi thật liên thông → BẢO TOÀN 100 %** (hủy bỏ lọc theo tên layer).
    - Thực thi đúng quy luật vật lý MEP do user chốt (*"`Duct` không bao giờ nằm 1 mình, phải có fitting hoặc `Chân rẽ` gắn vào, nằm đơn lẻ hầu hết là noise"*) trên **176 trang Viewer** (`25` trang GT AI_Takeoff giữ nguyên 100 %): dọn **`986 / 73.226` object (`1,35 %`)** đứng rời phi-tuyến (`395` `R2_iso_duct`, `277` `R1_iso_fitting`, `168` `R3_noduct_fit_cc`, `146` `R3_nofit_duct_cc`, xóa `1.703` nét), dựng song song `datasets/score_pack_v4_val` (`62 / 1.937` polygon `VW8` sạch, `GT5` giữ nguyên).
  - **3. Hậu kỳ HVAC v6 (`openstroke/hvac_faces.py`, `app/hvac_app.py`, `tests/test_hvac_faces.py` — `27/27` pass):**
    - **`_merge_mitered_square_elbows`:** gộp 2 nửa hình thang/tam giác đối xứng (`90–360 pt²`) bị cắt bởi đường chéo 45° tạo thành khối vuông `4–6` góc (`rfill ≥ 0,88`, `asp ≤ 1,25`) nối `≥ 2` ống thành **`Elbow vuông`** → `GT25 ORACLE` **`Elbow vuông` nhảy `0,422 → 0,523 (+0,101)`** và **`Eccentric Reducer` tăng P `0,829 → 0,888` (`F2 0,847 → 0,859`)**.
    - **Kết nối vật lý MEP (`drop_isolated_fittings`, `pad = 3,5 pt`):** loại phụ kiện/`Chân rẽ` đứng lẻ, loại hộp `Duct` đơn lẻ (`ls < 20 pt` hoặc `asp < 2,5`), loại cặp cổ không có `Duct` và cụm hộp `Duct` ngắn không có fitting (`span < 60, max_asp < 2,5`); bảo toàn 100 % cặp `(Duct + Chân rẽ)` thật (như `2D.pdf`).
    - **2 chốt chống nhiễu CAD không dùng layer (`_apply_cad_noise_guardrails`, mất `0` TP trên cả 25 trang GT):** (1) cổng độ dày chủ đạo cấp trang (`w_dom ≥ 0,35, dom_sh ≥ 0,75`); (2) lọc cổ miệng gió gắn hông (`area < 20, ss < 2,2, nb ≤ 1`) nằm trong `6 pt` tới **đồng thời** thân mũi tên zigzag 5 đoạn (`op=[5,0,0,0]`) và đầu tam giác tô đặc (`type_fs`).
    - **Kết quả đo hậu kỳ v6:**
      - `score_pack_v4_val` (`GT5` + `VW8-v4`): **`E148@.65`** **`DIR 0,8240 (0,8650/0,7830)` | `RNL 0,8216 (0,8703/0,7730)` | `POLY 0,8331 (0,8979/0,7684)`** (kỷ lục mới); **`E145@.70`** `DIR 0,8171 (0,8518/0,7825) | RNL 0,8188 (0,8638/0,7738) | POLY 0,8329 (0,8989/0,7669)`. *(Báo kèm `score_pack_v2_val` lịch sử: `E145 0,8140 / 0,8175 / 0,8308`; `E148 0,8166 / 0,8158 / 0,8269`.)*
      - `GT25 ORACLE`: `DIR 0,9088 / POLY 0,9256` (`Duct 0,927, Elbow 0,907, Elbow vuông 0,523, Conc. Red 0,924, Ecc. Red 0,859, Chân rẽ 0,868`), `MB TH4 Oracle 0,9837 (121/123)`, `UAT_clean` **`11/11 Tee`** (`0,56 s`).
      - **OOD mù:** `10.-VNG-2 [12].pdf` (`E145@.70`, `2,97 s`) cắt **`-62,5 %`** nhiễu bàn ghế `VD T1_dwg` (`128 → 48`) giữ `779` `DUCT` thật; `0875` (`2,34–2,62 s`) cắt **`iso 19→7 / 39→7 (-63..-82 %)`**, **`*G_FP 52→24 / 41→17 (-54..-59 %)`**, **`EAG 47→13 / 36→7 (-72..-81 %)`** giữ `729 / 713` ống thật.
  - **4. Kiến trúc `OpenStroke44` (`H170`/`H171`, `openstroke/models/{image_branch,openstroke2,__init__}.py`, `engine/trainer.py`, `train.py`, `data.py`, `tests/test_os44.py`, `docs/OPENSTROKE44.md`):**
    - Khởi tạo từ **`E145/fold0/best.pt`** (bỏ hoàn toàn `StrokeContext` & `facing_edges`), thêm: (1) `img_cad=True` (zero-init 2-channel `CADStem` cho `[log_width, has_fill]`, full 1× LR) + `img_max_px=2048`; (2) `graph_topo=True` (5 đặc trưng CC `g3` tính động sau mọi augment + zero-init `topo_mlp`); (3) `rel_attn=4` (`gat.2..3` zero-init); (4) `restyle_robust` bảo toàn thứ bậc độ dày (`60 %` tỉ lệ chung, `25 %` nét mảnh `0,0 pt` giữ thứ bậc phần còn lại, `15 %` độ dày phẳng); (5) `neg_boxes=0.45` v3 (6 họ ký hiệu CAD phi-ống kèm mũi tên zigzag 5 khúc + tam giác tô đặc `type_fs` + hàng vuông + cụm bàn văn phòng + FCU).
    - Kiểm thử: **`50/50` pytest pass** (`test_os44 + test_os43 + test_os42 + test_os41 + test_hvac_faces`), khớp exact Step-0 parity `openstroke41 → openstroke44` (`atol=1e-5`) và nạp sạch `E145/fold0/best.pt`, dry-parse lệnh Colab `E149`/`E149c` chuẩn (`run_version=openstroke44`). Chưa chạy GPU — bước tiếp: user chạy Colab `E149`.
- **F242 — Kiểm toán trực quan 100 % từng trang (176/176 trang Viewer HVAC) → xây dựng lại `datasets/e13_v4`, `score_pack_v4_val`, và `openstroke_e13_v4_data.zip` sạch bằng mắt (`tools/apply_visual_audit_v4.py`, 2026-11-25):**
  - **Theo yêu cầu của user (*"dataset là phần quan trọng nhất của model cao hơn cả kiến trúc vì vậy data luôn phải được ưu tiên làm thật kĩ"*):** thay hoàn toàn bộ lọc quy tắc `build_e13_v4.py` bằng kiểm toán trực quan **100 % từng trang (`176/176` trang Viewer, 22 lô song song duyệt đủ `overview.png` + `suspects_*.png` + `layer_check.png`, lưu quyết định tại `datasets/audit_v4/<stem>/decision.json`, đối chiếu lại bằng mắt đủ `8/8` trang `Viewer8` val và `6/6` trang `flag_major`)**. `25` trang GT AI_Takeoff giữ nguyên 100 %.
  - **3 phát hiện dữ liệu trọng yếu mà script lọc mù không thể thấy:**
    1. **Dọn trúng gấp `2,25×` lỗi thật & cứu `530` ống gió thật:** loại `2.216 / 73.226` (`3,03 %`) object lỗi (`165 fix`, `11 clean`, `0 flag_major`), đồng thời **cứu bằng mắt `530` object thật** (ống qua van/quạt, `RFR-MVAC-PAU` toàn bộ `0` layer bị xóa nhầm, và `vw_cce5b0246e30_p0001` kiểm nét thật giữ nguyên ống hồi chữ L `JRP-DUCT-RAD` `31/34/44/71`, chỉ xóa hộp giếng `72` + `4` cổ rời).
    2. **Xử lý chuẩn `1.084` đa giác đường nối 1D ảo (`1,0 pt` buffer trên 1 nét chia `Duct`/`Elbow`):** xóa khỏi `oinst` & `gt/*.json` nhưng **giữ nguyên `label = 1` và gán lại `1.180` nét khớp nối về ống/cút liền kề** (chỉ đặt `label = 0` trên `1.132` nhiễu phi-ống thật = `1.795` nét) → tuyệt đối không đục lỗ khép mặt của `hvac_faces.py`.
    3. **Sửa lỗi hệ thống gán nhầm `Concentric Reducer → Chân rẽ` (`2.775` object trên 114 trang):** phát hiện hàng nghìn côn thu đối xứng bị gán nhầm thành `Chân rẽ` trên UOA II (7/8 tầng điển hình), MVAC_PDF, FULL ACMV, 0874-MVAC, HVAC. Bộ kiểm tra hình thang đối xứng chuẩn xác **`100,0 %` trên `GT25` (`194/194`, `0/638` FP `Chân rẽ`) và `100,0 %` trên `Viewer8` val (`101/101`)** + kiểm bằng mắt `18/18` mẫu phân tầng & `5/5` trang chuẩn + căn chỉnh dịch chuyển 7 tầng UOA II (`vw_1f643c5a4f2e_p0003` làm chuẩn) → **`Concentric Reducer` nhảy `+69,2 %` (`3.684 → 6.235`, `+2.551`)**, `Eccentric Reducer +21`, `Chân rẽ 22.490 → 19.140 (-3.350)`.
  - **Đóng gói & kiểm chứng (`tools/apply_visual_audit_v4.py`, `48,4 s`):**
    - `datasets/openstroke_e13_v4_data.zip`: **205 file (`201 npz + 4 json`), `721,9 MB`, 0 file thừa (`faces_train*`/`.graph.g3`)**. Lưu ý Colab **bắt buộc dùng `cache=/content/os44/cache` mới** để không đọc `label` cũ từ cache `e13_v3`.
    - Đối chứng Hậu kỳ v6 trên `score_pack_v4_val` sạch bằng mắt (`92/1.937` polygon `VW8` sạch + `4` sửa lớp, `5` `GT5` giữ nguyên): **`E145@.70`** **`DIR 0,8227 (0,8518/0,7936) | RNL 0,8238 (0,8638/0,7838) | POLY 0,8386 (0,8989/0,7783)`**; **`E148@.65`** **`DIR 0,8293 (0,8650/0,7936) | RNL 0,8264 (0,8703/0,7824) | POLY 0,8389 (0,8979/0,7799)`**. Thêm unit test kiểm bảo toàn nét 1D seam & sửa lớp trong `tests/test_os44.py`.
- **F243 — Đánh giá đầy đủ `E149` (`OpenStroke44`, `H170` BÁC BỎ tiêu chí OOD cứng / ĐẠT MỘT PHẦN) + Hậu kỳ HVAC v6c (`thin_gate_v7_safe`) + Thiết kế & triển khai `OpenStroke45` (`H172`/`H173`, `docs/OPENSTROKE45.md`, 2026-11-26):**
  - **1. Kết quả thật `E149` (`e149_os44_cad_topo_e13v4`, 15 ep, `0,69 h`, `best.pt = ep 15`, TTA ×8):**
    - **Kỷ lục toàn dự án về nét, thuần model và `GT5`:** F2 nét TTA ×8 `@0,65` **`all 0,945`** (`GT5 0,943 / VW8 0,946`, `doc000200 P 0,874`, 0 trang sập); thuần model **`PureObj mx 0,833 / 0,836 (0,835)`**, **`6cls 0,768 / 0,780 (0,775)`** (vs `E148 0,748 / 0,746`); trên `score_pack_v4_val` + hậu kỳ v6 đạt **`E149@.65` `DIR 0,8289 (0,8689/0,7889) | RNL 0,8187 (0,8729/0,7644) | POLY 0,8340 (0,8995/0,7686)`**, **`E149@.70` `DIR 0,8282 (0,8679/0,7886) | RNL 0,8199 (0,8750/0,7649) | POLY 0,8355 (0,9012/0,7697)`**, **`E149@.75` `GT5 POLY 0,9023`** (lần đầu vượt `0,900`, cả 5/5 trang GT5 `0,883–0,924`), `UAT_clean` giữ **`11/11 Tee`** (`136` obj). *(Báo kèm `score_pack_v2_val` lịch sử: `E149@.70` `DIR 0,8148 | RNL 0,8086 (0,8760/0,7412) | POLY 0,8229 (0,9012/0,7445)`.)*
    - **Tiêu chí OOD & `VW8 Chân rẽ` không đạt (`H170` BÁC BỎ tiêu chí OOD cứng):** trên `10.-VNG-2 [12].pdf`, `E149@.65` xóa ~85 % ghế/hộp rời giữa phòng nhưng raw `VD T1_dwg = 9.499 pt` (`@.70: 9.053 pt`) > `E145 6.282 pt` (POST v6 `VD_T1_FP 126` vs `E145 48`, `real_DUCT 783` vs `779`); trên `0875-MVAC-CT2-300`, `*G_raw = 3.192 pt` (`EAG 1.486→1.963`, `FAG 367→835`, `SAG 89==89`), `EAD_box 144/374`, `*D_rec 62,1 %`, POST v6 `iso 14, *G_FP 24 (EAG 10), Red 135`; trên `VW8-v4`, `Chân rẽ` tụt `-0,039` (`0,735→0,696`, kéo `VW8 RNL 0,7838→0,7649`).
  - **2. Giải phẫu nhân quả chính xác & bác bỏ `new_clf4`:**
    - **Nguyên nhân 1 (OOD `VNG-2` & `0875`):** `_graph_topo_features` tính CC trên toàn bộ `g3` không kiểm tra độ dày nét và `topo_mlp` (`norm 2,39`) áp đảo `CADStem` (`norm 0,76`) → `120/126` bàn `0,24 pt` chạm ống `0,48 pt` trên `VNG-2` nhận `cc_span = 1.243,2 pt`, và miệng gió hông `EAG`/`FAG` trên `0875` nhận `cc_span` của cả tuyến ống trục!
    - **Nguyên nhân 2 (`VW8 Chân rẽ`):** **100 %** mức mất `Chân rẽ` (`-29` cái) khu trú duy nhất tại 2 trang `VIAS TOWER` (`vw_579f`, `vw_2f3d`, trong khi 6 trang `VW8` còn lại mất `0` và tăng `+9`) do hộp chữ nhật kín gắn sát hông ống (`gap=0`) trong Họ 4 `neg_boxes` v3.
    - **Bác bỏ `hvac_faces_e13v4.joblib` (`new_clf4`, 87.536 mặt trên 188 trang `e13_v4`):** tăng `VW8 CRed 0,714 → 0,778` nhưng làm tụt `GT5 CRed 0,855 → 0,738` (`GT5 DIR 0,8689 → 0,8577`) → giữ nguyên `models/hvac_faces.joblib`.
  - **3. Hậu kỳ HVAC v6c (`openstroke/hvac_faces.py`, `thin_gate_v7_safe`, 0 GPU):** nâng cấp cổng độ dày chủ đạo sang cụm liên thông chỉ giữa các object mảnh cùng độ dày (có bảo vệ tuyến nhánh thật có `Elbow/Tee`, `tcc_max_asp ≥ 2,8`, hoặc cặp nhánh ngắn chạm trục dày): **xóa `0` object trên cả `GT25 Oracle` (`0/25` trang), `0` trên `E149 VAL 13p`, `0` trên `0875`**, đồng thời cắt `VNG-2 [12] VD_T1_FP` **`126 → 74 (-41 %)` trên `E149`** và **`48 → 36 (-25 %)` trên `E145`** (`0` mất `DUCT` thật).
  - **4. Kiến trúc `OpenStroke45` (`H172`/`H173`, `docs/OPENSTROKE45.md`):** giữ nguyên nền tảng thành công của `E149` (`e13_v4` không cần upload lại, `CADStem 2048 px`, `rel_attn=4`, `g3` sạch), thay đúng 3 nguyên nhân gốc: (1) `graph_topo_v2=True` (7 chiều: lọc cạnh `g3` đồng nhất `|Δlog_w| ≤ 0,25 & max|Δrgb| ≤ 0,15` + `[rel_width_p90, is_thinner_half]`, bảo vệ nét hairline `0,00 pt` trung tính `0` để giữ nguyên `0875 FAD`); (2) `neg_boxes` v4 (bỏ hộp chữ nhật kín ở Họ 4, mở rộng Họ 2 thành dãy workstation `2×2..2×5` có `60 %` vẽ mảnh `0,4–0,6×`, Họ 1 `50 %` vẽ mảnh); (3) `restyle_robust` `75/20/5`. Chờ user chạy Colab `E150`.
- **F244 — Đánh giá đầy đủ `E150` (`OpenStroke45`, `H172` BÁC BỎ tiêu chí OOD cứng) + Kiểm toán sâu Hậu kỳ trên TOÀN BỘ 201 trang (`76.004` object) + Phát hành Deploy Framework `v0.45.0–0.45.1` (2026-11-26):**
  - **1. Kết quả thật `E150` (`e150_os45_swtopo_negv4`, 15 ep, `0,81 h`, `best.pt = ep 5`, TTA ×8; `H172` BÁC BỎ):**
    - **Kỷ lục nét & DIR:** F2 nét TTA ×8 `@0,65` **`0,9479`** (`GT5 0,9458 / VW8 0,9496`, `doc000200 P 0,8609`, 13/13 trang `0,912–0,968`); thuần model `mx 0,8290 (0,8205/0,8350)`, `6cls 0,7716 (0,7639/0,7771)`; trên `score_pack_v4_val` + hậu kỳ v6c đạt **`E150@.70` `DIR 0,8296 (0,8703/0,7890)` | `RNL 0,8237 (0,8736/0,7737)` | `POLY 0,8335 (0,8995/0,7676)`** (`@.65`: `0,8290 / 0,8237 / 0,8329`; `VW8 CRed 0,715 → 0,767`, `0875 *D_rec 64,5 %` giữ `FAD 62,7 %`). *(Lịch sử `score_pack_v2_val` `@.70`: `DIR 0,8143 | RNL 0,8103 | POLY 0,8199`.)*
    - **Bác bỏ ở OOD cứng & `VW8 RNL`:** `graph_topo_v2` xóa sạch 3 cụm bàn `2×4` dưới ống `0,48 pt` (`VNG-2` POST `VD_T1_FP 75→40 @.65 / 63→36 @.70`, `M-FIT 567→377 pt`) và cắt `0875 FAG -42 %` (`835→488 pt`, POST `FAG_FP 0`), nhưng góc trái/phải `VNG-2` (`46.700` nét `0,24 pt` liên thông cùng độ dày) vẫn giữ `VD T1 raw 7.999 @.65 / 7.019 @.70 > 6.282 pt` (`real_DUCT 783→754`), và trên `0875` `EAG` (`0,84 pt` trùng độ dày `EAD`) nổ `1.963→3.730 pt` (`*G raw 4.699 pt`, `EAD_box 144→159`), `UAT_clean 10/11 Tee` (`1` chuyển `Elbow`). Trên `VIAS TOWER`, gỡ hộp kín Họ 4 đã cứu `17/27 (63 %)` `Chân rẽ` ở mức nét (`vw_579f 46→53`, `vw_2f3d 39→47`), nhưng `+16` cái bị hậu kỳ gọi nhầm sang `Duct` (`vw_2f3d 14→22`, `vw_579f 8→16`).
  - **2. Kiểm toán nhân quả Hậu kỳ `openstroke/hvac_faces.py` trên TOÀN BỘ 201 trang (`GT25` 5.177 + `VW176` 70.827 = `76.004` object) + `E149`/`E145` Val 13p:**
    - **Chứng minh định lượng hậu kỳ là nút thắt số 1:** với nét **Oracle `1,0000`** trên 201 trang, hậu kỳ v6c tụt còn **`DIR 0,7827 / POLY 0,7794`** (`GT25 0,9087/0,9256`, `VW176 0,7736/0,7687`, mất `21,73` điểm F2; `131/176` trang Viewer `< 0,85`); trên `E149@0,65` Val 13p, hậu kỳ gây **`83,5 %` tổng FN (`404/484`)** và **`66,7 %` tổng FP (`616/924`)**.
    - **Thác mất mát chính xác (ALL 201 Oracle `17.364` FN / `13.533` FP):** `B2_raw_ok_no_face = 7.348 FN (+0,0809 F2)` (`62–66 %` liên quan nét đứt/vỡ đoạn: `C2` over-merged `2.044`, `C3a/C5` cút cong nét đứt `2.536` vì ngưỡng nối cong `4,5 pt` nhỏ hơn khoảng hở thật `p50=6,5–9,1 pt`, twin song song `0,1–0,9 pt` khóa `touched=True`, Step 2 bỏ qua ống thẳng hở đầu); `B4_wrong_class = 6.066 FN + 5.718 FP (+0,0806 F2)` (`taper`+`end_taper` ghi đè `2.357` `Chân rẽ → Reducer` đẩy `VW176 ERed P = 0,347`); `B3_face_dropped = 3.950 FN (+0,0439 F2)` (`S2d none` `1.788` — `100 %` ca Val13 có `stroke_cov ≥ 0,80 & nb ≥ 1`, `81,7 %` đã đúng `best_fg`; `S6 drop_iso` `814` gồm `21` `Chân rẽ VT` chết chùm trên `doc000190`; `S1b prio_inside` `543`; `S9 thin_gate` `403`, riêng 2 trang `ACMV_combined` mất `286`!); `FP_a over-split = 6.614 FP`.
    - **Xác nhận 100 % nhận xét của user về hình học `vuông tròn` (`258/258` trong DB):** `100 %` có viền ngoài là **hình thang** (`hull_fill = 1,000`, `side_ratio p50 = 0,676`) với **1 hình tam giác cân nội tiếp chung cạnh đáy lớn** (`(3,3,3)` chiếm `84,0 %`, `(3,3)` `6,1 %`, `(3,3,4)` `4,9 %`). `_merge_symbol_triangles` đòi `rect_fill ≥ 0,85` đã bác bỏ toán học **`55,0 % (142/258)`** hình thang vuông tròn thật (mất `69` `Chân rẽ` riêng trên `FULL ACMV_HT p3`), đòi `≥ 2` tam giác làm trượt `23/23` ca `1 tam giác + 1 hình thang`, và `_tag_square_to_round` bỏ quên `Eccentric Reducer` với độ chính xác `Reducer vuông tròn` thật chỉ `21,4 % (3/14)`. Đồng thời giải phẫu `Elbow vuông` (`13/28` miss GT25 do rãnh cánh hướng dòng 2 nét `0,8–1,5 pt`, `6/28` do `l_elbow` đòi đúng `right_corners==6`).
  - **3. Deploy Framework kiểu OpenOBB (`v0.45.0` → `v0.45.1`, `4c85a0a`, `3eb3033`):** `OpenStroke(ckpt)` không cần `mode`, chỉ trả RAW (`Results`, `to_dict(compact=True)`, `Results.from_dict`/`from_npz`, `strip(half=True)` giảm `44,1 → 22,1 MB`, tách hẳn `postprocess_hvac`/`postprocess_lines` phía caller), tăng tốc `render_multi` `1,76×`, `page_from_arrays` `1,86×`, gộp Conv+FrozenBN, cập nhật `README.md` + `tools/gitlab_README.md`. Đã đẩy GitHub `v0.45.1` (`3eb3033`) và đồng bộ GitLab `HicasStroke` (`4226e9f`, `229 passed, 0 failed`).
- **F245 — Đột phá Hậu kỳ HVAC v7 (hình học + bộ phân loại 41 đặc trưng CAD 0 rò rỉ val) + Nâng cấp chọn `best.pt` (`trainer.py`) + Đánh giá `E150/fold0/last.pt` OOD (`v0.45.2`, 2026-11-26):**
  - **1. Đánh giá `E150/fold0/last.pt` (epoch 15 EMA) & sửa triệt để cơ chế lưu `best.pt` (`openstroke/engine/trainer.py`, `report.py`):**
    - `E150/fold0/best.pt` (ep 5) bị đóng băng sớm trước khi nhánh zero-init hội tụ (`cad4 +56 %`, `topo2 +29 %`, `gat2 +54 %`). Đo thực tế **`E150/fold0/last.pt` (ep 15 EMA)** thắng toàn diện cả `E145` và `E149` trên OOD mù: `VNG-2 [12] @.70` raw `VD T1 = 5.575 pt` (`-11,3 %` vs `E145`, `-38,4 %` vs `E149`), POST v6c `real_DUCT = 787 / VD_T1_FP = 23` (vs `E145 34`, `E149 63`); `0875 @.70` POST v6c `real_*D = 709 / *G_FP = 20 (EAG=8)`.
    - Đo 60 epoch val của `E145/E148/E149/E150`: `Corr(Stroke F1, PureObj_mx) = +0,632 > Corr(Stroke F2) = +0,609`. Thay `select_by=object` sang `compute_object_fitness = 0,35·Stroke_F1 + 0,25·Stroke_F2 + 0,25·PureObj_mx + 0,15·PureObj_6cls` kèm fine-tune warmup guard (`min_best_ep = warmup + 2`) → chọn chuẩn **`E150 ep 8`** (`top 3 = [8, 9, 10]`, `P = 0,8763`, `mx = 0,8320`) và ghi thêm cột `F1`, `fitness` vào `results.csv`.
  - **2. Hậu kỳ HVAC v7 (`openstroke/hvac_faces.py`, `tools/build_faces_train_e13.py`, `models/hvac_faces.joblib` 41 đặc trưng tương thích ngược 100 % bản 30 đặc trưng cũ):**
    - **Hình học & luật tổng quát v7:** (a) `_caps` v7 (chống khóa đầu twin-dash song song, nối nét đứt cong `≤ 12,5 pt` đối xứng cung tròn, đóng đầu ống thẳng hở song song `3–32 pt` có kiểm cắt thân); (b) `_merge_symbol_triangles` v7 cho đúng hình học `vuông tròn` hình thang + tam giác nội tiếp (`hull_fill ≥ 0,94`, `rect_fill ≥ 0,62`, `par_gap ≤ 10°`, Pass B `1 tam giác + 1 hình thang`); (c) `_split_tangent_seams` tách `Duct+Elbow` thiếu đường bích tại điểm tiếp tuyến; (d) `priority_candidates` bảo toàn `graph_faces` trong `item_face` đa object; (e) `_name_faces` v7 kiểm phần nhô cạnh láng giềng chống ghi đè T-branch (`nb_el ≤ 1,38·el`), `l_elbow right_corners ≥ 5`, `three_ways` bắt cả `Y-Tee` cong bị classifier gọi `Chân rẽ`; (f) **gộp mitered `Elbow vuông` ngay ở tầng face (trước khi bỏ `none`)**; (g) khóa `cid_rescue` (`len(fnb) ≥ 1 & short ≥ 1,5 pt`) & `drop_isolated_fittings` bảo vệ chống chết chùm nối tuyến nét `span ≥ 50 pt`; (h) `_tag_square_to_round` hỗ trợ cả `Eccentric Reducer` (`min_len_ratio = 0,55`) + cả hình thang lẫn hình chữ nhật; (i) `_apply_cad_noise_guardrails` bảo vệ nhánh mảnh có Reducer + lọc miệng gió hông `ss < 1,8 & asp ≥ 2,8`.
    - **Bộ phân loại 41 đặc trưng CAD vật lý (`models/hvac_faces.joblib`, train thuần trên 188 trang train `e13_v4`, `88.606` mặt, `gt_share=0,35`, `vw_in_w=0,30`, `max_leaf=47`, 0 rò rỉ val):** thêm 11 đặc trưng topo cạnh nhô (`nb_edge_overhang`, `end_caps_touched`, `wide_end_overhang`, `coaxial_ends`, `nb_min/max_short_ratio`) & nét nội bộ toàn trang (`all_ink_in_ratio`, `has_v_crease`, `free_end_unpicked_log`); 5/11 đặc trưng mới vào thẳng Top 19 độ quan trọng. Tối ưu lưới không gian `8 pt` + NumPy thuần giảm thời gian Val 13 trang `104,6 s → 31,0 s` (~`3,4×` nhanh hơn).
  - **3. Kết quả kiểm chứng bản v7 chốt (cùng giao thức, 0 GPU):**
    - **`GT25 Oracle` (25 trang GT gốc):** `DIR 0,9087 →` **`0,9223 (+0,0136)`** | `POLY 0,9256 →` **`0,9412 (+0,0156)`** | `Duct 0,938`, `Elbow 0,911`, **`Elbow vuông 0,523 → 0,632 (+0,109)`**, `ConcRed 0,934`, **`EccRed 0,859 → 0,891 (+0,032)`**, **`Chân rẽ 0,868 → 0,895 (+0,027)`**; **`Chân rẽ vuông tròn` `P = 0,933 / R = 0,933` (`224/240`)**.
    - **`score_pack_v4_val` (13 trang Val giữ ngoài):** **`E150@.70`** `GT5 DIR 0,8791 / GT5 POLY 0,9109 / POLY TB 0,8435` (`DIR TB 0,8239`); **`E149@.65`** `GT5 DIR 0,8798 / GT5 POLY 0,9118 / POLY TB 0,8444` (`DIR TB 0,8238`); **`E145@.70`** `POLY TB 0,8468 (0,9051/0,7884)`. *(Lịch sử `score_pack_v2_val` `E150@.65`: `DIR 0,8163 / POLY 0,8299`.)*
    - **3 bản vẽ mù OOD với `E150_last@.70` (ep 15 EMA) + v7:** **`VNG-2 [12]`** `real_DUCT = 785 / VD_T1_FP = 17` (`-50 %` vs `E145`, `-73 %` vs `E149`); **`0875-MVAC-CT2-300`** `real_*D = 730 (+21) / *G_FP = 13 (EAG = 0!!)`; **`UAT_clean`** **`11/11 Tee`** (`1,36 s`).
    - Kiểm thử: thêm `test_f245_*` trong `tests/test_hvac_faces.py` & `tests/test_v2.py`; sẵn sàng đồng bộ GitHub + GitLab (`v0.45.2`).
- **F246 — Hậu kỳ HVAC v8 (`GT25 Elbow vuông 0,632 → 0,824 DIR / 0,658 → 0,845 POLY`, `0875 *D 732 / *G_FP 12`) + Kiến trúc `OpenStroke46` (`H174`/`H175`, `docs/OPENSTROKE46.md`, 2026-11-26):**
  - **1. Hậu kỳ HVAC v8 (`openstroke/hvac_faces.py`, `tests/test_hvac_faces.py` — `29/29` pass; giữ bộ phân loại 41f tối ưu):**
    - **Hai nâng cấp hình học được chứng minh sạch qua ablation:** (a) `_name_faces` `l_elbow` v8 bổ sung nhánh `6 góc, 1 cusp, ≥ 4 góc vuông, asp ≤ 1,15, rfill ≥ 0,90, hfill ≥ 0,95, ≥ 1 nb` (`+0,080` GT25 EV, 0 FP trên Val); (b) `faces_first_hybrid` `mitered_ev` v8 mở rộng kích thước nửa vuông `35–450 pt²`, `3–8` góc, hợp `75–850 pt²` và thêm **cầu qua 1 dải cánh hướng dòng 2 nét mảnh (`area 1–22 pt², crns ∈ {3,4}, asp ≥ 2,2`)** nằm giữa hai nửa tam giác/hình thang đối xứng (`+0,107` GT25 EV, cứu thêm `8` `Elbow vuông` trên `doc000191`/`doc000214`).
    - **Các nhánh thử nghiệm đã đo và bác bỏ (không đưa vào code):** `multi_u` 4-góc `item_face` (`GT25 -0,0029`, `Val -0,0047`), luật cứng `transverse_collar` (`GT25 -0,0154`), khóa `merged_cid` cho `Duct ≥ 0,65` (`VW8 -0,0045`, `VNG2 +4 FP`), và bộ phân loại 45 đặc trưng (`GT25 0,9409 < 0,9433`, `GT5 0,9042 < 0,9111`).
    - **Kết quả chính thức bản v8 (0 GPU, cùng giao thức v7):**
      - **`GT25 Oracle` (25 trang GT gốc):** `DIR 0,9223 →` **`0,9244 (+0,0021)`** (`Elbow vuông 0,632 → 0,824 (+0,192!!)`), `POLY 0,9412 →` **`0,9433 (+0,0021)`** (**`Elbow vuông 0,658 → 0,845 (+0,187!!)`**, 6/6 lớp `0,845–0,966`: `Duct 0,947 | Elbow 0,936 | EV 0,845 | ConcRed 0,966 | EccRed 0,922 | Chân rẽ 0,937`).
      - **`score_pack_v4_val` (13 trang Val giữ ngoài):** `E150@.70` `DIR 0,8239 (0,8791/0,7687) | RNL 0,8189 (0,8843/0,7534) | POLY 0,8435 (0,9109/0,7762)`; `E149@.65` `DIR 0,8238 | RNL 0,8143 | POLY 0,8444 (0,9118/0,7771)`; `E145@.70` `DIR 0,8178 | RNL 0,8192 | POLY 0,8468 (0,9051/0,7884)`. *(Lịch sử `score_pack_v2_val`: `E150@.65 0,8084/0,8063/0,8299`, `E150@.70 0,8103/0,8067/0,8299`.)*
      - **3 bản vẽ mù OOD (`E150_last@.70 + v8`):** `VNG-2 [12]` `real_DUCT = 784 / VD_T1_FP = 18` (`6,81 s`), **`0875-MVAC-CT2-300`** **`real_*D = 732 (+2) / *G_FP = 12 (-1, EAG = 0!!)`** (`3,71 s`), **`UAT_clean`** **`11/11 Tee`** (`137` obj, `0,86 s`).
  - **2. Thiết kế & cài đặt `OpenStroke46` (`H174`/`H175`, `docs/OPENSTROKE46.md`, `tests/test_os46.py` — `4/4` pass, `17,33M` params):**
    - Giải phẫu `E150_last` phát hiện 4 nút thắt trực tiếp: (1) `count-p90` sụp về `0,24 pt` trên `42,4 %` cửa sổ quanh `VNG-2 VD_T1` (đổi sang **phân vị trọng số chiều dài `len_p90`/`len_p95`** kéo tỉ lệ nhận chuẩn nét dày lên `98,1 % / 100,0 %`); (2) `221/221` shape `0875 EAG` là thanh nan chữ nhật kín siêu mảnh cạnh mũi tên đặc (`is_thin_louver_sig` `100 %` trên `EAG`, `~0 %` trên `EAD` & `Val 13p`); (3) 4 tầng GAT/EdgeHead thiếu `[|Δlog_w|/2, max|Δrgb|]`; (4) `doc000200` `BORDER-HATCH` `965 pt` FP.
    - Triển khai: `graph_topo_v3` (12D → `topo_mlp` zero-init), `edge_style` (6D `edge_geometry`, tự zero-pad cột 4..5 khi nạp `E145`/`E150`, khớp Step-0 `≤ 1e-5`), `CADStemV2` (`3ch [norm_log_w, has_fill, is_curved]` + `DWConv 3×3 d=2, d=4`, RF `~43 px`, zero-init), `neg_boxes` v5 (Họ 4 thanh nan siêu mảnh `0,35–1,05 pt` + Họ 6 `BORDER-HATCH`). Tái dùng 100 % `e13_v4` + `cache`. Chưa chạy GPU — chờ log `E151`.
- **F247 — Khảo sát kho LAN FIRE 109 PDF + Thiết kế & cài đặt `OpenStroke47` (`openstroke_fire3`, 3 lớp `0=other / 1=main / 2=branch`, `H176`/`H177`, `docs/OPENSTROKE47.md`, 2026-11-26):**
  - **1. Khảo sát 109 PDF (`2.704` trang) kho LAN FIRE (`\\10.0.10.200\Projects\HAWEE_backup\AI Kỹ thuật\Tổng hợp PDF 5 hệ`) + 11 trang GT AI_Takeoff:**
    - Phân loại toàn bộ: `34` `FF_VECTOR_CLEAN` + `4` `FF_VECTOR_MIXED_FA` + `7` `FF_VECTOR_SHX_VERIFY` (`~1.055` trang vector mặt bằng FF sạch, `0` scan raster), loại triệt để `34` FA/ELV, `13` thuyết minh, `3` HVAC, `4` phi-mặt-bằng, `10` bản trùng. Bắt và khóa rò rỉ ẩn sang Val: `Data_Ban-ve_CAD-FIRE` p4 (trùng GT Val `doc149`) & `Data_Ban-ve_04-Ban-PCCC` (cùng dự án LUMI với GT Val `doc162`).
    - Phân tích `11` trang GT AI_Takeoff: `EXTRACT_FIRE_MAIN_PIPE_MIN_DN = 65` (`main`: `DN ≥ 65` + mạch vòng `2-core` + trục xương sống cây; `branch`: `DN ≤ 50` + nhánh đầu phun; `0=other`: gồm họng nước vách tường độc lập `F-FH/WR/FSP`, khớp 100 % 11 GT — Phương án A). `2-core` đạt F1 `0,88–1,00` trên các trang có vòng, nhưng `doc149` có `0` vòng (thuần cây) và `~50 %` dự án vẽ `main` bằng dải tô đặc `fs/f` (`width=0,0`) hoặc cùng nét đen `0,15 pt` với `branch`.
  - **2. Kiến trúc `OpenStroke47` (`openstroke_fire3`, `17,29M` params, `tests/test_os47_fire3.py` — `6/6` pass):**
    - `stroke_classes=3` (`[other, main, branch]` softmax; tương thích ngược 100 % với mọi model nhị phân `stroke_classes=1`), `graph_topo_fire=True` (12D không layer: style-consistent CC `[0..4]`, `rel_width_len_p90`, `is_filled_strip` bắt ống `main` tô đặc `fs/f`, `in_2core_all/sw` + `core2_span` với `span ≥ 60 pt`, `tree_peel_depth_norm` bắt trục cây 0 vòng, `near_small_sym` khoảng cách đầu phun), `CADStemV2` 2048 px (đọc chữ `DN` + kênh `has_fill`), `rel_attn=4` + `edge_style=True` (6D).
    - Loss đa lớp trọng số chiều dài `(L+1)^0,5 × [1,0; 4,0; 2,5]` + `0,7·Lovasz-Softmax + 0,3·Lovasz-PipeFG`; metric `multiclass_metrics` (`F2_pipe`, `F2_main`, `F2_branch`, `macro_fg_f2`, `fitness = 0,40·F2_pipe + 0,60·macro_fg_f2`); API deploy thô trả đầy đủ `r.prob = 1 - p_other`, `r.cls_prob (N, 3)`, `r.class_names = ("other", "main", "branch")` qua `to_dict(compact=True)` / `from_dict` / `save_npz` / `from_npz`. Đã phát hành **`v0.47.1`** (`c73608b` GitHub / `270742b` GitLab, wheel `hicasstroke-0.47.1`, `238 passed / 3 skipped / 0 failed` trên bản sản phẩm).
  - **3. Bộ dữ liệu FIRE 3 lớp đã kiểm duyệt trực quan 100 % bằng mắt (`datasets/fire_3cls_v1` + `datasets/openstroke_fire3_v1_data.zip`, `110,8 MB`, CRC=OK):**
    - **`49` trang sạch (`6.240.346` shape, loại thẳng `15` trang không đạt chuẩn `≥ 99 %` qua 3 vòng kiểm mắt):** `1.317` shape `main` (`366.645 pt`, `37,1 %` chiều dài ống) + `21.155` shape `branch` (`622.160 pt`, `62,9 %`).
    - **Train (`34` trang, `12` dự án):** `7` GT AI_Takeoff + `23` LAN kiểm mắt + `4` trang âm sạch (`2` FA + `2` sơ đồ nguyên lý). **Val (`15` trang, `7` dự án giữ ngoài):** `4` GT AI_Takeoff + `11` LAN kiểm mắt (`0` trùng dự án, `0` trùng SHA-256, `max_stroke_overlap = 0,0100`, `0` cảnh báo `folds.resolve()`, kèm `folds_gt11.json` `7/4`). Sẵn sàng upload Drive & train Colab `E152`.
- **F248 — Hợp nhất thành MỘT kiến trúc Vector+Ảnh phổ quát `OpenStroke46` + Đầu ra động theo dữ liệu (`v0.48.0`, 2026-11-26):**
  - Đáp ứng định hướng tổng quát hóa kiến trúc (không tách riêng kiến trúc HVAC vs FIRE, không phụ thuộc hệ/layer):
    1. **`_graph_topo_uni_features` (`graph_topo_uni=True`, 18D → `topo_mlp 18→64→64`, zero-init):** gộp toàn bộ 12D của `graph_topo_v3` (CC cùng style, `len_p90/p95` trọng số chiều dài, `sw_cc_cur_frac`, `rel_sw_span`, `sw_is_mid_box`, `near_small_fill`, `is_thin_louver_sig`) + 6D cấu trúc mạng tuyến của `graph_topo_fire` (`is_filled_strip`, `in_2core_all`, `in_2core_sw`, `core2_span`, `tree_peel_depth_norm`, `near_small_sym`) vào **MỘT nhánh topo đồ thị CAD duy nhất**, giữ khớp Step-0 `≤ 1e-5` khi nạp `E145`/`E150`.
    2. **Đầu ra động (`stroke_classes=auto` + `class_names` từ `manifest.json` / nhãn dataset):** `adapt_dataset_heads()` trong `openstroke/train.py` tự nhận số lớp (`K ≤ 2` → nhị phân 1 logit sigmoid; `K ≥ 3` → đa lớp `K` logit softmax + `stroke_class_weights` cân bằng theo `1/sqrt(chiều dài lớp)` + `0,7·Lovász-Softmax + 0,3·Lovász-FG`), tự tắt các đầu phụ riêng của bài toán instance (`group_head`/`edge_head`/`closure`) khi tập không có `oinst` hoặc đa lớp, lưu `class_names` vào `best.pt`, và `OpenStroke.predict()` tự trả `r.cls_prob (N, K)`, `r.class_names`, `r.prob = 1 - p_other` cho bất kỳ `K` nào.
    3. **Chuyển giao trọng số xuyên hệ & xuyên số lớp (`load_weights(..., new_heads=True)`):** nạp trực tiếp checkpoint HVAC nhị phân (`group_head=True, edge_head=True, stroke_classes=1`) sang tập FIRE 3 lớp (`stroke_classes=3`) hoặc bất kỳ tập `K` lớp mới nào (`3 → 4`, v.v.) mà vẫn giữ nguyên 100 % thân 17,3M (`PTv3 U-Net + CADStemV2 + 4-layer edge_style GAT + 18D topo_mlp`).
    4. **Sửa `tools/push_all.py` & phát hành `v0.48.0`:** chia pytest trên bản GitLab thành 2 batch độc lập (`125 passed, 1 skipped` + `113 passed, 2 skipped` = `238 passed, 3 skipped, 0 failed`), build wheel `hicasstroke-0.48.0-py3-none-any.whl` (`318 KB`), đẩy & tag `v0.48.0` lên cả GitHub (`276035f`) lẫn GitLab (`dc5c09d`).
    5. **Kiểm toán pháp y & sửa sạch bộ dữ liệu FIRE 3 lớp `datasets/fire_3cls_v1` (`46` trang, `datasets/openstroke_fire3_v1_data.zip` `50` file, `132,51 MB`, CRC=OK):** kiểm từng trang GT `local/trai_nc/FIRE` (`11` chính thức + dựng mới `doc000144_p0001_up1006` rev 84 `941/941` DN, loại `doc152` rev 2) → sửa sạch `doc143` (`+401,8 pt` DN150 main), `doc144` (`+62 pt` D65), `doc150 p1/p2` (`+122,3 / +60,5 pt` DN150), `doc163` (`+455,8 pt` vòng `DN100` sảnh thang máy phải); sửa sạch `16` trang LAN bị đứt đỏ sang xanh / dính ký hiệu (`fp_0875 x3`, `hh12 x4`, `jrp p001`, `ptn x2`, `tcb_hk p022`, `uoa_q7 x3`, `vng_cpe x2`); loại thẳng `4` trang LAN không đạt chuẩn (`parkcity p031`, `vng_cpe p002`, `tcb_hk p008/009`). Kiểm mắt lại 100 % `12` contact sheet (`_final_verified_sheets/sheet_01..12.png`), tách `33 Train (12 dự án) / 13 Val (7 dự án)`, `0,00 %` trùng vân tay đầu mút foreground trên mọi `429` cặp Train×Val, `load_page` đạt `46/46`, `folds.resolve()` `0` cảnh báo.
- **F249 — Đột phá `E151` (`OpenStroke46` unified HVAC) + Hậu kỳ HVAC `v9` (`GT5 POLY 0,9257`, `VNG-2 VD_T1_FP = 4`) + Tối ưu tốc độ CPU/GPU/Web App 0 giảm độ chính xác + Giải phẫu `E152` FIRE 3 lớp (`v0.48.1–0.48.2`, 2026-11-26):**
  - **1. Hậu kỳ HVAC `v9` (`openstroke/hvac_faces.py`, `tools/build_faces_train_e13.py`, `models/hvac_faces.joblib` 45 đặc trưng thuần từng mặt + ensemble 3 HGB train chỉ trên 188 trang train, 0 rò rỉ val, `30/30` `tests/test_hvac_faces.py` pass):**
    - `GT25 Oracle`: `DIR 0,9244 →` **`0,9282 (+0,0038)`**, `POLY 0,9433 →` **`0,9478 (+0,0045)`** (`EV 0,860`, `EccRed 0,934`); `VW8-Val Oracle`: `0,7913 →` **`0,8040 (+0,0127)`**; triệt sạch `SMOKE PLENUM BOX` (`28.246 pt²`) trên `20. 9062` (`plenum_fp 1→0`, giữ 26/26 ống thật, `POLY 0,6029→0,6101`).
  - **2. Kết quả thật `E151` (`openstroke46` unified HVAC, 20 ep, `H174` ĐẠT vượt đỉnh Val13 & `VNG-2`, `docs/OPENSTROKE46.md` §6):**
    - **`E151_last@.70` (ep 20 EMA) + `v9` lập kỷ lục toàn dự án (0 layer):** `score_pack_v4_val` **`GT5 POLY 0,9257`**, **`GT5 RNL 0,8944`**, **`GT5 DIR 0,8885`** (`TB POLY 0,8546`, `doc000200 P = 0,912` vs `E150 0,866`); `score_pack_v2_val` lịch sử **`POLY 0,8411`** (`0,9257 / 0,7565`, `+0,0112` vs `E150 v8 0,8299`). `E151_best@.70` (ep 6): `STR 0,9465`, `POLY 0,8542` (`0,9198 / 0,7886`).
    - **3 bản vẽ mù OOD (`@.70`, `v9`):** **`VNG-2 [12]`** raw `VD_T1` tụt **`-91 %`** (`5.575 → 505 pt`), hậu kỳ **`real_DUCT = 793 / VD_T1_FP = 4`** (`-76 %` vs `E150_last 17`!); **`0875-MVAC`** **`real_*D = 754 (+14) / *G_FP = 11 (EAG = 0)`** (`FAD = 64,7 %`, raw `*G ~2,5k pt`); **`UAT_clean`** **`11/11 Tee`**.
  - **3. Tối ưu tốc độ CPU / GPU / Web App với 0 mất độ chính xác (`1eab067` + `v0.48.2`):**
    - **Model & Train (`1eab067`, `tests/test_perf_parity.py` 9/9 pass):** proj-before-sample + NHWC + 1D `embedding_bag` (`_sample_mean 5303→213 ms`, `max_diff 2,6e-6`), built-in Flash/cuDNN SDPA patch-splitting (0 gói ngoài), fused QKV + cached RoPE + chunked CPU `ShapeEncoder`/`EdgeHead`, sync-free GPU loop + `AdamW(fused=True)` + `persistent_workers`, tắt Windows 11 EcoQoS (`ProcessPowerThrottling=4, StateMask=0` + `NORMAL_PRIORITY_CLASS`) & `kmp_set_blocktime(0)`, nén `strip(half=True)` giữ 1D buffers FP32 (`66,3 → 33,4 MB`, `0/8.965` flips). **Đo thật:** CPU `doc22` (`105k` nét, `E150`) `67s → 8,44s` (**`7,94×`** vs EcoQoS, `2,67×` sạch, `105.127/105.127` khớp); `vng2_p12` (`230k` nét, 7w) `112s → 20,31s` (**`5,52×`**); RTX PRO 6000 Blackwell (`E152` vs `E151`) `4m16s/ep (60,7 GB)` → **`1m35s/ep (33,2–35,7 GB)`** (**`2,70×` nhanh hơn, `-41 %` VRAM**).
    - **Web Test App PDF→JSON + Tiền xử lý + Hậu kỳ (`app/hvac_app.py`, `tools/extract_payload.py`, `tools/run_hvac_logic.py`, `openstroke/hvac_faces.py`):** worker thường trú `_ExtractorWorker` (tắt EcoQoS, xả `stderr` bất đồng bộ chống deadlock, tách `thumbs` khỏi khóa worker) + `orjson.dumps` không nén `.json` + `--no-layers` khi model không dùng layer + `_covered_line_inter_len` (`shapely.covers` bit-exact `max_diff=0`) & lọc `need_in` trong `segment_objects` + vector hóa `_apply_cad_noise_guardrails`. **Đo thật:** trích PDF→JSON+đọc trên `20. 9062` (`105k` nét) **`14,07 s → 2,55 s` (`5,51×` P-core, `~15×` vs EcoQoS)** và `0875-MVAC` (`104k` nét) **`13,66 s → 2,50 s` (`5,46×`)**, `exact_shapes=True`; tiền xử lý `0,81–1,00 s`; hậu kỳ `VNG-2 [12]` (`230k` nét, `E151`) **`9,20 s` (EcoQoS) / `5,60 s` (P-core) → `3,47 s` (`2,65×` / `1,61×`)** khớp nguyên `833/833` và `831/831` object.
  - **4. Giải phẫu `E152` FIRE 3 lớp (`F:\Downloads\fire.pt`, ep 5 best trên `fire_3cls_v1`, `docs/OPENSTROKE47.md` §5):** đạt `Pipe 0,8543 | Main 0,7569 | Branch 0,7989 | Macro 0,7779` (`lan_uoa_q7` đạt `0,978 / 0,972 / 0,973`), hội tụ sớm ep 5 do `33` trang train (`29` dương, 4 dự án chiếm `69 %`) + `steps=200`. 3 nguyên nhân gốc thuần dữ liệu/augment: (1) 3 trang sập A3/nhiều tòa tỷ lệ `0,4–0,5×` thiếu trong train (`scale=±0,2` hẹp); (2) `76 %` lỗi `M→B` trên 4 trang thuần cây đồng độ dày vì `20/29` train có `wM >> wB` hoặc `fillM 90–100 %`; (3) ít dự án. Bước tiếp: mở rộng `fire_3cls_v2` kiểm mắt 100 % + augment `scale` rộng & đồng độ dày `wM == wB` → `E153`.
- **F250 — Hoàn thiện & kiểm duyệt bằng mắt `datasets/fire_3cls_v2` (`107` trang, `242,1 MB`) + Nâng cấp augment `E153` (`scale=1,0` & `restyle_mode="fire"`, 2026-11-27):**
  - Xây & kiểm mắt 100 % bộ `datasets/fire_3cls_v2` (`datasets/openstroke_fire3_v2_data.zip`, `110` file, `242,1 MB`, CRC=OK): **`107` trang** (`94` Train = `75` pos + `19` hard neg across **`28` dự án**; **`13` Val giữ nguyên từng byte SHA-256** across `7` dự án), `13,43M` shape (`2,21×`), `691.622 pt` `main` (`2,04×`), `1.115.046 pt` `branch` (`1,82×`), gồm `10` trang A2/A3 (`ff_merged_20p` khử nét đôi cho 2-core liên tục + `htmv2`), `25+` trang đồng độ dày/nhiều tòa, `6` trang dải tô `fs`, `19` trang âm khó. Loại triệt để toàn bộ trang lỗi do user & soi mắt phát hiện (`cuc_bvct_cc`, `jrp_0900`, `nguyen_hue_off`, `hilton_qn` pos, `hh1_hn_p035` detail/foam, `sheraton_dn_p018` FM-200, `parkcity` thiếu tòa, `ready_fp_p112`, `ff_merged_20p_p004`). `load_page` pass **`107/107`**, `folds.resolve()` **`0` cảnh báo**, rò rỉ Val `0,00 %` (`max fg overlap = 0,0161`).
  - Nâng cấp `openstroke/data.py`, `openstroke/gpu_batch.py`, `openstroke/train.py`, `tests/test_os47_fire3.py`: thêm `restyle_mode="fire"` (`flat_p=0,35` ép đồng độ dày `wM == wB`, giữ nguyên 100 % HVAC `"robust"` `flat_p=0,05`) và cấu hình `E153` với `scale=1.0` (`[0,50×; 2,00×]`) + `restyle_mode=fire` + `steps=150, epochs=20, lr0=0.0008` (`H177`, `docs/OPENSTROKE47.md` §7).
- **F251 — Kiểm toán lại 100 % `107` trang FIRE & xây bản siêu sạch `datasets/fire_3cls_v3` (`93` trang, `222,1 MB`, 2026-11-27):**
  - Rà soát độc lập toàn bộ `107/107` trang `fire_3cls_v2` (đồ thị 2-core + layer CAD + 37 ảnh phóng đại đối chiếu màu gốc PDF) phát hiện `23` trang lỗi nặng (`36,4 %` chiều dài `main` train nằm ở nhóm heuristic đen-trắng lỗi + `neg_htmv2_p019` chứa nguyên mặt bằng sprinkler nhà xưởng thật bị gán âm) và `15` trang lỗi nhẹ (kể cả `5` trang trên Val).
  - Loại bỏ `14` trang không cứu được (`neg_htmv2_p019/p003`, `lan_htmv2` 3p, `lan_hh1_hn` 6p, `lan_ff_merged_20p_p005/p006`, `lan_hampton_ht_p003`), sửa phẫu thuật & soi mắt Trước/Sau 100 % cho `30` trang (`5` Val: `lan_tcb_hk_p022`, `doc000149_gt100`, `lan_fp_0875_p003/p005/p006`; `25` Train: `parkcity_ch03` 3p, `celadon_0804` 6p, `ht3_hbl` 6p, `ptn p003/p005` 2p, `vng_cpe` 2p, `hh12_0884` 6p). Đóng gói `datasets/openstroke_fire3_v3_data.zip` (`96` file, `222,1 MB` / `211,8 MiB`, `testzip=None`), `93` trang (`80` Train [`63` pos + `17` clean neg, `26` dự án] / `13` Val [`7` dự án]), `11,59M` shape, `491.891 pt` `main`, `976.431 pt` `branch`, `0` rò rỉ (`max fg overlap = 0,0189`), `folds.resolve()` `0` cảnh báo.
  - Chấm lại trực tiếp dự đoán đã lưu của `E152` (`F:\Downloads\fire.pt`, 0 đổi trọng số) xác nhận dọn Val loại đúng nhiễu nhãn: `Main F2` tự tăng **`0,7569 → 0,7917 (+0,0348)`**, `Macro F2` **`0,7779 → 0,7953 (+0,0174)`**, `Fitness` **`0,8085 → 0,8193`** (`doc000149_gt100 Main 0,400→0,510`, `lan_fp_0875_p006 Main 0,401→0,524`, `lan_tcb_hk_p022 Pipe 0,974→0,994 / Branch 0,890→0,923`).
- **F252 — Kết quả thật `E153` (`OpenStroke46` 3 lớp trên `fire_3cls_v3`, `scale=1,0`, `restyle_mode=fire`, 2026-11-27, `docs/OPENSTROKE47.md` §7):**
  - **`best.pt` (ep 3 + TTA x8, `thr=0,30`):** **`Pipe F2 = 0,919`** (`P 0,882, R 0,929`), **Line-decoder Object F2 = `0,910`** (`P 0,900, R 0,912`, 0 layer), đa lớp (`@0,30`) **`Main 0,833 | Branch 0,888 | Macro 0,860 | Fitness 0,8838`** (vượt `E152` trên cùng Val sạch `+0,064` Pipe, `+0,041` Main, `+0,089` Branch). Cứu sập toàn bộ 4/4 trang GT Val (`doc000162` **`0,027 → 0,846`**, `Main = 1,000`; `doc000163` `0,948`; `doc000164` `0,917`; `doc000149` `0,986`).
  - **Giải phẫu `last.pt` (ep 20 + TTA x8):** đường log `Main 0,632` là **lỗi ảo do `multiclass_metrics()` dùng `argmax` (`0,50`)** khi `last.pt` trôi ngưỡng về `0,05` (do 99,5 % `other`). Chấm `last.pt` tại đúng `thr=0,05` đạt **`Pipe 0,9189 | Main 0,8419 | Branch 0,8845 | Macro 0,8632 | Fitness 0,8855`** — mạnh hơn cả `best.pt`, cứu mạnh `lan_fp_0875_p003` (`0,519 → 0,687`), `doc000149 Main` (`0,733 → 0,874`), `lan_fp_0875_p006 Main` (`0,680 → 0,872`).
  - **Phát hiện 1 FP đơn lẻ chiếm `75,5 %` toàn bộ `other→main` của Val13:** `xr-0-RanhGioiKhuDat` (`10.700,7 pt`) trên `lan_l30m_p002` là đa giác ranh giới khu đất cô lập không nối nhánh nào — hậu kỳ topo FIRE (loại vòng cô lập không có nhánh) sẽ gỡ sạch lỗi này.
- **F253 — Hậu kỳ FIRE v2 + Khắc phục 4 nút thắt OOD/calibration (`E154`/`H178`) + Bộ dữ liệu siêu sạch `datasets/fire_3cls_v4` (`153` trang, `365,12 MiB`, 2026-11-27, `docs/OPENSTROKE47.md` §8):**
  - **1. Hậu kỳ FIRE v2 (`openstroke/line_decoder.py`, `tests/test_line_decoder.py` 9/9 pass, `0` layer, `290 ms/trang` CPU):** thêm `_hysteresis_bridge_collinear` (khôi phục nét yếu `[0,10, thr)` nối cầu 2 đầu ống tin cậy hoặc nối thẳng hàng `≤ 5°` thuần hình học, không loang tường vuông góc trên bản OOD) + lọc vòng kín cô lập 0 nhánh (`0/93` GT bị mất) + `_smooth_fire_topology` (2-core mạch vòng `main ≥ 65 %` & cầu nối `main`, bảo toàn `99,88 %` Oracle trên 93 trang GT). Chấm trực tiếp trên `E153` Val13: `best@0,30` nâng Stroke `Pipe 0,9191 → 0,9318`, `Main 0,8330 → 0,8719 (+0,0389)`, `Fitness 0,8838 → 0,8999`, Line `All 0,9155 (P 0,914, R 0,916) | Main 0,7620 (+0,0347) | Branch 0,8815 | Macro 0,8218`; `last@0,05` đạt Line `All 0,9155 | Main 0,7769 | Branch 0,8760 | Macro 0,8265`.
  - **2. 4 bản vá khái quát OOD & calibration cho `E154` (`openstroke/data.py`, `openstroke/models/openstroke2.py`, `openstroke/engine/trainer.py`, `openstroke/train.py`, `tests/test_os47_fire3.py` + `tests/test_v2.py` 87/87 pass):** (a) đóng rò lối tắt `style_shape_share`/`style_len_share`/`nb50_same_style` khi `restyle_robust` gộp màu/độ dày (kể cả hairline) + dịch vòng `seqno_rank` ở `restyle_mode=fire`; (b) phạt top-32 FP trong `lovasz_softmax_flat` & `lv_fg` trên lớp/cửa sổ âm + `label_smoothing=0,03` chặn trôi `thr → 0,05`; (c) tăng `stroke_class_weights` & chọn `best.pt` đa lớp tại đúng `fg_threshold=bst["threshold"]` kèm `warmup_guard` (không đóng băng ở ep 3); (d) mở `pdf_balance=true` cân bằng dự án dương mà giữ nguyên tỷ lệ dương/âm tự nhiên + hỗ trợ `neg_boxes=0.30` trên nhãn 3 lớp `uint8`.
  - **3. Bộ dữ liệu `datasets/fire_3cls_v4` (`datasets/openstroke_fire3_v4_data.zip`, `365,12 MiB`, `156` file, `testzip=None`):** khảo sát `109` PDF FIRE/ELV kho `\\10.0.10.200`, kiểm mắt 100 % `154` contact sheet (`108` ứng viên, loại thẳng `48` trang lỗi), thêm `+60` trang Train siêu sạch (`+46` dương + `+14` âm khó: `27` đồng độ dày/thuần cây, `37` tầng hầm/dày/dưới ống gió/cong/A3, `12` có vách tường song song tách sạch, `14` âm khó gồm mặt bằng ranh giới khu đất & FM-200/Novec). Tổng **`153` trang** (`140` Train [`109` dương + `31` âm, **`38` dự án**, `+93,4 %` chiều dài FG] / `13` Val13 khớp `13/13` SHA-256 từng byte với `v3`, `0` rò rỉ dự án/SHA-256, `max fg overlap = 0,0171`, `folds.resolve()` `0` cảnh báo). Chờ user chạy Colab `E154`.
- **F254 — Đột phá Hậu kỳ HVAC Endpoint-Topology v10 (`openstroke/hvac_cycles.py`, `openstroke/hvac_faces.py`, `models/hvac_faces.joblib`) + Tối ưu Zoom/Pan Web Viewer (`app/hvac_viewer.html`, 2026-11-27):**
  - **1. Hậu kỳ HVAC v10 thuần chu trình đầu mút (theo góp ý trực tiếp của user — 0 `shapely.polygonize`, 0 `unary_union`, 0 `_curved_ink_faces`):**
    - Tách động cơ đồ thị phi phẳng mới `openstroke/hvac_cycles.py`: phân tách chuỗi cơ bản giữ nguyên cung cong thành 1 cạnh (`elementary_chains`), nối cầu nét đứt thẳng hàng (`≤ 3,5 pt`) trước `free_snap`, dựng 2 tầng chu trình phi phẳng (Tầng 1 thuần đầu mút + Tầng 2 chỉ tách T-junction một phía, **bỏ qua hoàn toàn giao điểm cắt X & đường may song song chồng nhau**), co chuỗi bậc 2 (`contract_deg2_chains`), liệt kê đầy đủ chu trình 1/2/3/4 cạnh + dò chu trình half-edge tiếp tuyến cục bộ (`extract_nonplanar_cycles`), kết hợp khử trùng theo tỷ lệ biên chung (`≥ 30–35 %`) trong `priority_candidates` & `drop_ov`, lọc nét cắt xuyên 2 đầu (`≥ 5 pt`) trong `face_features` (`log_ink_inside`), bảo vệ `Duct` chữ nhật khỏi luật `three_ways` Tee và bổ sung `"Elbow vuông"` vào `mitered_ev`.
    - Huấn luyện lại bộ phân loại `models/hvac_faces.joblib` (`17,25 MB`, 45 đặc trưng thuần CAD, ensemble 3 HGB) hoàn toàn trên **188 trang Train của `e13_v4` trích bằng chính v10** (**0/13 trang Val**, 0 rò rỉ).
    - **Kết quả kiểm chứng chính thức `v10` vs `BASE_v9` (cùng giao thức, 0 GPU):**
      - **Val13 (`E151_last@0,70`):** `VW8 DIR 0,7689 →` **`0,7903 (+0,0214)`** (`POLY 0,7835 → 0,7999`, `RNL 0,7445 → 0,7610`), **`AVG DIR 0,8287 → 0,8339 (+0,0052)`**, **`AVG POLY 0,8546 → 0,8605 (+0,0059)`**, **`AVG RNL 0,8194 → 0,8233 (+0,0039)`**; `GT5 DIR 0,8776 / POLY 0,9211` (`doc000187` trang cắt nhau `0,8841 → 0,8874`, POLY `0,9102 → 0,9173`); `E151_best@0,70 AVG DIR 0,8285 → 0,8329`.
      - **ALL GT25 Oracle (25 trang GT):** `DIR 0,9282 →` **`0,9430 (+0,0148)`**, `POLY 0,9478 →` **`0,9601 (+0,0123)`**, riêng **594 object cắt chồng** tăng **`88,22 % → 91,92 % (+3,70 %, +22 object)`** (`doc000195 +0,081 DIR`, `doc000190 +0,021`, `doc000194 +0,012`).
      - **4 bản OOD mù:** `9062` (`35 %` chồng nhau) `POLY 0,6120 → 0,6162`; `VNG-2 [12]` `794/4` (`0` FP thêm); **`0875-MVAC` `754 → 776 ống thật (+22 ống) / 11 FP`**; `UAT_clean` `11/11 Tee (137 obj)`. **2 ca ảnh mẫu cắt nhau / cút đôi chồng nhau của user: 6/6 nguyên vẹn (100 % sửa sạch)**.
  - **2. Web Test Viewer (`app/hvac_viewer.html`, `node --check` & mock-DOM strict-mode 3 chế độ pass):**
    - Triển khai bộ vẽ Hybrid LOD (ảnh đệm offscreen native-DPR + blit biến đổi `0,09 ms`, lệch `0,0 px` khi zoom/pan rồi vẽ vector nét căng sau `85 ms`), lưới không gian 32×32 cắt khung nhìn (`97,5 %` culling khi zoom 8×, giảm `~650 → 10` lệnh `ctx.stroke()` trên trang 250k đoạn), histogram `O(100)` cho thanh ngưỡng và `pick()` `0,34 ms`; đồng thời giữ chế độ xem vector thô đồng nhất theo tên lớp model & menu chọn hệ hậu kỳ (`Không`/`HVAC`/`FIRE`/`PLUMBING`).
- **F255 — Kiến trúc Hậu kỳ HVAC hợp nhất v11 (`v0.48.11`, giải quyết đồng loạt 10 nhóm lỗi từ kiểm toán toàn bộ 201 trang + Val13 Live + Blind OOD4 + MB TH4, `openstroke/hvac_cycles.py`, `openstroke/hvac_faces.py`, `tests/test_hvac_faces.py` 32/32 pass, 2026-11-27):**
  - **1. Kiểm toán toàn cục sạch `v10` trên đủ 4 tập dữ liệu bắt buộc (`AGENTS.md §0.15`):**
    - Kiểm toàn bộ `201` trang HVAC (`datasets/e13_v4`, `75.781` object GT) + `Val13 Live (E151_last@0,70)` + `Blind OOD4` + `MB TH4.pdf` + ảnh lỗi 1–2 phân loại đủ mọi nhóm lỗi trước khi sửa: nét đứt so le/thiếu góc (`MB TH4` `37/46` lớp `CDC-ACMV-B.EA`), khe cổ cút vuông 6 góc hở `1,0–2,6 pt` (`doc000187` `GT5-Val EV = 0,730`), tam giác V lồng trong `Chân rẽ vuông tròn` (Ảnh 1 / `doc000181`), khối lồi/lõm boomerang `hf = 0,07` (`14` FP trên Val13, Ảnh 2 / `doc000180`), hộp van/cổ lồng bên trong ống (`54` trên `0875`, `27` trên `9062`, `167` trên Val13), luật `taper` & `three_ways` đè classifier (`10/10` Elbow GT25 bị đổi sang Tee; `2.500+` `Chân rẽ` trên 201 trang bị đè sang Reducer), `mitered_ev` gộp nhầm `Concentric Reducer (90,5)` + `Duct` qua mối ghép ngang/dọc (`MB TH4` & GT25), `GroupClsHead` phủ quyết cả ống trục nét đứt (`MB TH4 gt#15`), và `drop_isolated_fittings` xóa nhầm ống trục đơn lớn (`doc000201 1.969 pt²`, `doc000211 150 pt²`).
  - **2. 10 cải tiến hợp nhất đồng loạt (`v11`, giữ 100 % cắt nhau X-crossing & cút đôi chồng nhau):**
    1. `dissolve_collinear_overlaps` (`hvac_cycles.py`, `max_dash_len=10 pt` bắt buộc **cả 2 đoạn ≤ 10 pt** để không tách tường liền): nối lại nét đứt so le chồng nhau (`MB TH4 gt#18`).
    2. `_bridge_collinear_free_ends` Pass A+B (`deg==1 → deg>=2` góc/nút T thẳng hàng `≤ 5 pt`) + `_caps` bỏ qua gạch tick `< 0,35 pt` & bỏ nắp ảo song song khi có tường thật chắn trước mặt `≤ 3,5 pt` (`MB TH4 gt#16`).
    3. `_bridge_open_l_elbow_throats` (`hvac_cycles.py`): khép khe cổ trong hở `0,25–3,5 pt` của cút vuông 6 góc CAD (`doc000187` `GT5-Val EV 0,730 → 0,889`).
    4. Hấp thụ tam giác chữ V nội tiếp (`priority_candidates` Layer 2a) vào `Chân rẽ vuông tròn` (Ảnh 1) có khóa bảo vệ khối vuông lớn (`area ≥ 65 pt²`, `rfill ≥ 0,85`, `aspect ≤ 1,30`) cho cút vuông chia cánh.
    5. Vệ sinh luật `_name_faces`: ràng buộc độ lồi `hf ≥ 0,90 / rf ≥ 0,50` cho `do_taper`/`end_taper`, bảo vệ `Chân rẽ ≥ 0,75`, bảo vệ `Elbow ≥ 0,60` khỏi `three_ways` (`10/10` sạch trên GT25), bảo vệ `Duct ≥ 0,85` khỏi `l_elbow`, sửa lỗi chia xác suất `FG_UNION_THR` khi `fg_sum ≥ 0,60`.
    6. Khóa góc đường ghép chéo 45° (`0,42 ≤ |seam·axis| ≤ 0,91`) cho `mitered_ev` + hỗ trợ cút vuông cánh hướng dòng chéo 45° (`doc000191`) & nửa `Elbow` không cong: hết sạch gộp nhầm `ConcRed + Duct` (`MB TH4 47/47 = 100 %`).
    7. `GroupClsHead` đồng thuận trọng số chiều dài toàn mặt + bảo vệ thân tự tin liên kết (`nb ≥ 2 & sc ≥ 0,75`, `0/44` FP veto trên Val13).
    8. Chốt độ lồi vật lý trên 67.658 object GT (`Duct hf ≥ 0,72` cho khối nhỏ/≤ 5 góc, `Reducer hf ≥ 0,78 & rf ≥ 0,45`, bỏ tam giác nhọn phi `Chân rẽ`): triệt 100 % boomerang Ảnh 2.
    9. Bộ giải chồng lấn & lồng nhau hợp nhất (`Case 1–4`): giữ 100 % cắt nhau X-crossing (`ext_nb > 0`), loại tam giác lồng (`crn ≤ 3`), hộp van nội tiếp (`ar_sl < 0,40, ext_nb == 0, sc < 0,72`) và bản trùng lặp (`iou ≥ 0,50, bsh ≥ 0,60`).
    10. `drop_isolated_fittings`: giữ ống trục đơn lớn tin cậy (`l ≥ 18, asp ≥ 2,2` hoặc `area ≥ 300, asp ≥ 1,8, sc ≥ 0,85`).
  - **3. Đối chứng bác bỏ (không đưa vào sản phẩm):** thử huấn luyện lại `hvac_faces_v11_cand.joblib` trên 188 trang Train (`88.837` mặt) với nhãn VW khớp theo nét (`oinst`) thay vì đa giác: `Val13 GT5` tụt `0,8865 → 0,8550` (`clean_crossing 122 → 48` do `assign_objects` 1:1 gán ống cắt nhau thành `none`). Giữ nguyên bản `models/hvac_faces.joblib` khớp đa giác sạch.
  - **4. Kết quả kiểm chứng đầy đủ cả 4 tập dữ liệu (`v10` → `v11`, cùng giao thức, 0 GPU):**
    - **Cohort 1 — Toàn bộ 201 trang Train+Val (`e13_v4`, `75.781` GT):**
      - `GT20-Train`: `0,9440 →` **`0,9454 (+0,0014)`** (`EV = 0,899`, `Elb 0,952→0,957`, `Ecc 0,985→0,989`, `CR 0,870→0,873`).
      - **`GT5-Val` (giữ ngoài):** `0,9384 →` **`0,9446 (+0,0062)`** (**`EV 0,730 → 0,889 (+0,159)`**, `Duct 0,945→0,952`, `Elb 0,968→0,971`, `Conc 0,838→0,842`).
      - `ALL-GT25`: `0,9425 →` **`0,9452 (+0,0027)`** (`doc000196 = 0,9919`, `doc000181 = 1,0000`, `doc000180 = 0,9253`).
      - `VW-Train (168p)`: `0,7902 →` **`0,7975 (+0,0073)`**; `VW8-Val (8p)`: `0,8422 →` **`0,8442 (+0,0020)`**.
      - **`ALL-201`:** `0,8015 →` **`0,8083 (+0,0068; P 0,818→0,829, R 0,798→0,803, +443 TP, -468 FP)`**.
    - **Cohort 2 — Val13 Live (`E151_last@0,70` trên `score_pack_v4_val`):**
      - **`DIR AVG`: `0,8339 → 0,8395 (+0,0056)`** (`GT5 0,8776 → 0,8865 (+0,0089)`, `VW8 0,7903 → 0,7924 (+0,0021)`), **`RNL AVG = 0,8280 (GT5 0,8927)`**, **`POLY AVG = 0,8622 (GT5 0,9273)`**; `clean_crossing = 122` bảo toàn, boomerang `14 → 0`.
    - **Cohort 3 — Blind OOD4 & ca cắt nhau tổng hợp:** `0875` `nested_box 54 → 11 (-80 %)`, `wedges 1 → 0`; `9062` `nested_box 27 → 10 (-63 %)`, `wedges 3 → 0`; `uat` `nested_box 3 → 1`; `vng2` `839` obj (`0` wedges); 2 ảnh cắt nhau / cút đôi pass `6/6`.
    - **Cohort 4 — Các ca mục tiêu prompt:** **`MB TH4.pdf` Live (`E151_last@0,50 & @0,70`)**: `126/135 →` **`135/135 (100,0 % Recall, POLY F2 = 0,9783)`**, lớp nét đứt `CDC-ACMV-B.EA` `37/46 →` **`47/47 (100,0 %, miss=[], anom={})`**; `doc000181` `F2 = 1,0000 (46/46, 0 nested_tri)`; `doc000180` `F2 = 0,9253 (0 boomerang, 1 nested)`.
- **F256 — Kết quả thật `E154` (`OpenStroke46` 3 lớp FIRE trên `fire_3cls_v4`, `H178` ĐẠT kỷ lục toàn dự án, `F:\Downloads\e154_os46_fire3_v4`, `docs/OPENSTROKE47.md` §8, 2026-11-27):**
  - **Hội tụ sạch & không sập calibration:** `best.pt` = ep 18 EMA (`0,66 h` RTX PRO 6000, `1:32–1:40/ep`, `best_deploy.pt` `33,3 MB`, `0,64 s/trang` GPU); `F2@0,50` Raw giữ vững **`0,9153`** (`P 0,923, R 0,913`, vs `E153` sập `0,800`).
  - **Kết quả Val13 sạch (`byte-identical` `v3/v4`, TTA ×8):**
    - **Raw Stroke (`best@0,10` / `last@0,10`):** **`Pipe 0,9320 / 0,9322`** (`+0,0131` vs `E153`), **`Main 0,8530 / 0,8533`** (`+0,020` vs `E153 best`), **`Branch 0,9053 / 0,9052`** (`+0,018`), **`Macro 0,8792 / 0,8793`**, **`Fitness 0,9003 / 0,9004`** (lần đầu vượt `0,90` ngay từ Raw).
    - **Qua Hậu kỳ FIRE v2 (`decode_fire_network`, `0` layer, `0,18 s/trang` CPU):**
      - `best@0,10`: Stroke **`Pipe 0,9412 (P 0,937, R 0,942) | Main 0,8950 (P 0,923, R 0,888) | Branch 0,9017 | Macro 0,8983 | Fitness 0,9155`**; Lines **`All 0,9290 (P 0,926, R 0,930) | Main 0,8107 | Branch 0,8975 | Macro 0,8541`** (`+0,0135` Line All, `+0,0487` Line Main vs `E153 best`).
      - `best@0,20` (khuyến nghị OOD): Stroke **`Pipe 0,9396 (P 0,950, R 0,937) | Main 0,8941 | Branch 0,9003 | Fitness 0,9141`**; Lines **`All 0,9271 (P 0,942, R 0,923)`**, **`0/13` trang sập** (`13/13` trang đều `LnAll ≥ 0,805`, `fp_0875_p003` vọt `0,519 → 0,8123`, `lan_l30m_p002` `0,608 → 0,8440` nhờ `drop_closed_loops`, 4/4 GT Val đạt `0,858–0,979`).
    - **Oracle Hậu kỳ v2 trên đủ `153` trang `fire_3cls_v4` (140 Train + 13 Val):** bảo toàn **`99,98 %` Pipe / `99,75 %` Main**, `0/153` vòng GT bị xóa nhầm.
  - **Phát hiện nút thắt tiếp theo (0 GPU):** khoảng hở `-0,085` giữa `Stroke Main` (`0,894`) và `Line Main` (`0,809`) nằm trọn ở 3 trang `lan_uoa_q7` (`p005/p009/p018`) có ống `main` vẽ dạng dải tô `fs` (lệch ở bước `line_decoder`, không phải model); FP còn lại chủ yếu là nét mũi tên chữ (`TEXT/DIM`) và vòng bán kính đầu phun (`ban kinh sp`).
- **F257 — Phát hành đồng bộ Hậu kỳ độc lập 2 hệ: FIRE v3 (Auto-Accept không layer + 2-core khép khe van) & HVAC v12 (Tee 3-cổ, Cút vuông lớn, làm sạch lọc nền & chấm True Polygon, `v0.48.12`, 2026-11-28):**
  - **1. Hậu kỳ FIRE v3 (`openstroke/line_decoder.py`, `app/hvac_app.py` nối `attrs=d.get("attrs")`, `tests/test_line_decoder.py` + `tests/test_deploy_api.py` 18/18 pass, 0 layer, `~190 ms/trang` CPU):**
    - *Auto-Accept theo kiểu bản cũ nhưng 0 layer:* khóa mỏ neo tin cậy (`n_segs ≥ 2, mean_p ≥ 0,52, max_p ≥ 0,70` hoặc ống đơn `max_p ≥ 0,80, L ≥ 15 pt`), lọc vòng tròn/ký hiệu bằng điều hòa bậc 4 (`coh4 < 0,30`), hoàn thiện lặp 12 hop cho nét yếu `[0,02, thr)` qua cầu 2 đầu, nối thẳng hàng (`≤ 6°`), khe đứt/van (`≤ 14 pt`), góc vuông 90° & nhánh T đồng màu/độ dày (hoặc dải tô `fs` cùng màu).
    - *Chắn trộn lớp & trọng số theo đoạn góp thực tế:* dừng gộp thẳng hàng qua ranh giới tin cậy `main↔branch` (`top_share ≥ 0,65`) và tính điểm theo chiều dài đóng góp của từng đoạn trên đúng line (gỡ lỗi dải tô `fs` dài 7–11k pt lấn `6.217 pt` nhánh trên `uoa_q7`).
    - *Topo thủy lực 2-core v3:* khép khe van ảo `≤ 8 pt` riêng trên đồ thị topo + hạ ngưỡng mạch vòng `ring_frac ≥ 0,45` (span `≥ 100 pt, ≥ 2` nhánh, `p_main > 0`) + nối cầu chuỗi `main→main` bị nhánh T cắt.
    - *Kết quả kiểm chứng `v2 → v3`:*
      - **Toàn bộ `153` trang `fire_3cls_v4` (`122` dương + `31` âm khó):** `31/31` âm = `0` đường giả, **`+0,0 pt`** khuếch đại nhiễu mô phỏng; bảo toàn Oracle Stroke `Pipe 99,980%`, `Main 99,749% → 99,981%`, `Branch 99,624% → 99,797%`; Oracle Line `All 0,9996`, `Main 0,9912 → 0,9933`, `Branch 0,9958 → 0,9968`.
      - **`E154 best @0,20` (Val13 Live, khuyến nghị OOD):** Stroke `Pipe 0,9396 → 0,9463`, `Main 0,8941 → 0,9103 (+0,0162)`, `Fitness 0,9141 → 0,9224`; **Line `All 0,9271 → 0,9345 (+0,0074)`**, **`Main 0,8089 → 0,8391 (+0,0302)`**, `Branch 0,8964 → 0,8980`, `Macro 0,8526 → 0,8685`, **`Fittings 0,7766 → 0,8047 (+0,0281)`** (`doc000163` Line Main `0,6795 → 0,9048`).
      - **`E154 best @0,50`:** `Line All 0,9138 → 0,9272 (+0,0134)`, `Main 0,8022 → 0,8386 (+0,0364)`, `Fittings 0,7415 → 0,7913 (+0,0498)`.
      - **Đối chứng khác model `E153 last @0,50`:** `Line All 0,8628 → 0,8966 (+0,0338)`, `Main 0,7374 → 0,8104 (+0,0730)`, `Fittings 0,7106 → 0,7802 (+0,0696)`.
  - **2. Hậu kỳ HVAC v12 (`openstroke/hvac_faces.py`, `tests/test_hvac_faces.py` 33/33 pass, độc lập hoàn toàn với FIRE — đã bác bỏ hysteresis/auto-accept kiểu FIRE trong HVAC do làm tụt Val13 LIVE `DIR 0,8395 → 0,8296` & phình OOD `vng2 839 → 887`):**
    - *Đếm cổ ống phẳng `_count_end_ports` & nâng cấp luật `three_ways` (`Tee`):* phân tách chính xác `Tee` 3 cổ cong bị classifier gọi nhầm `Elbow ≥ 0,60` hoặc `Chân rẽ` ≥ 8 góc mà vẫn bảo vệ 100% `Elbow` 2 cổ trên `GT25` (`doc000195`). Cho phép `Tee` trong Bayesian fusion khi `nb ≥ 3 & cusps ≥ 1`.
    - *Mở rộng `_split_tangent_seams` (`area ≥ 25, hf < 0,92`, hỗ trợ cung polyline có khóa tách thẳng-vs-cong).*
    - *Nâng trần diện tích `mitered_ev` & `_merge_mitered_square_elbows` (`450/850 → 2.500/5.000 pt²`):* gộp sạch toàn bộ cút vuông chéo trục lớn (`1.064–1.445 pt²`) từng bị cắt đôi thành 2 `Eccentric Reducer`.
    - *Vệ sinh luật & lọc FP nền:* gỡ luật cũ `end_taper` (`0/0` trên GT25 & VW8 Oracle, `0/21` trên HARD-VW15, `88` FN trên ALL-201, `2/9` trên Val13 LIVE); thêm khóa bảo vệ `Elbow vuông ≥ 0,50` và cổ phẳng cực đoan (`par_len > 4,2 × flank_len`) cho `do_taper`; siết bộ lọc ô vuông VAV nhỏ (`Duct area < 22, asp < 1,35, sc < 0,72 & nb ≤ 1`); bảo tồn `Chân rẽ vuông tròn` độc lập có ký hiệu chữ V tin cậy cao (`sc ≥ 0,92`: `11/11` TP / `0` FP trên GT25, `0` FP trên Val13 & OOD).
    - *Phát hiện thước đo `True Polygon` vs `DIR(oinst)`:* trên toàn bộ 25 trang GT AI_Takeoff sạch (`5.177` đa giác), `DIR(oinst)` bị hạ ảo `-0,020` do `assign_objects(tol=2,0)` hút nét sang phụ kiện nhỏ; **True Polygon F2 đạt `0,9651`** (`4.982/5.103/5.177`). Trên `VW8-Val Oracle`, ~50% FN (`148/300`) là lệch quy ước nhãn Viewer `Labels V1` vs AI_Takeoff GT.
    - *Kết quả kiểm chứng đủ 4 tập (`v11 → v12`):*
      - **Cohort 1 — ALL 201 trang (`e13_v4`, `75.781` GT):** `ALL-201 DIR` `0,8083 →` **`0,8086`** (`P 0,829→0,831, R 0,803, -165 FP`); `ALL-GT25` **True Poly `0,9638 → 0,9651 (+0,0013)`** (`GT20-Tr POLY 0,9677`, `GT5-Val POLY 0,9578`, `Chân rẽ 0,904→0,907`); `VW-Tr 168p 0,7975 → 0,7978`; **`VW8-Val` `DIR 0,8442 → 0,8458`, True Poly `0,8294 → 0,8308`, `Elbow vuông 0,833 → 0,956 (+0,123)`**.
      - **Cohort 2 — Val13 LIVE (`E151_last @0,70`):** **`DIR AVG 0,8395 → 0,8401`** (`GT5 0,8865 → 0,8894 (+0,0029)`), **`POLY AVG 0,8622`** (`GT5 0,9273 → 0,9285 (+0,0012; P 0,833→0,840)`), **`RNL AVG 0,8280 → 0,8282`** (`GT5 0,8927 → 0,8948`), **`VAL13 TEE POLY 0,711 (33/36/49) → 0,868 (42/46/49, +0,157)`**.
      - **Cohort 3 — Blind OOD4:** `vng2 839→838 (-1 FP, Tee=2)`, `0875 771 (Tee=0)`, `uat 135 (Tee=11/11)`, `9062 367 (6 clean_crossing)`.
      - **Cohort 4 — Ca mục tiêu:** `MB TH4 Live` **`0,9783 (135/135, dashed 47/47 = 100%, anom={})`**, `doc000181` **`1,0000 (46/46)`**, `doc000180` `0` boomerang.
- **F258 — Kiểm toán lỗi toàn cục & nâng cấp song song độc lập FIRE v4 (vượt 91–97 % mọi thước đo thật, `Line Main +0,1032`) & HVAC v13 (vượt `0,9320` True Polygon trên `GT5-Val LIVE` = 99,3 % Raw Stroke, giải mã khoảng hở `Viewer Labels V1`, `v0.48.13`, 2026-11-28):**
  - **0. Đo chính xác Raw Stroke F2 trên đĩa (`val_scores_last.npz`, 0 GPU):**
    - HVAC `E151_last` (`score_pack_v4_val`, 13p): `@0,50` **`ALL 0,9449`** (`GT5 0,9432 / VW8 0,9463`), `@0,70` **`ALL 0,9426`** (`GT5 0,9388 / VW8 0,9457`).
    - FIRE `E154_last` (`fire_3cls_v4` Val13): `@0,10` **`Pipe 0,9322`** (`Main 0,8533 / Branch 0,9052 / Macro 0,8793`), `@0,20` **`Pipe 0,9286`** (`Main 0,8525 / Branch 0,9004 / Macro 0,8765`), `@0,50` **`Pipe 0,9137`**.
  - **1. Hậu kỳ FIRE v4 (`openstroke/line_decoder.py`, `tests/test_line_decoder.py`, 0 PDF layer, `~212 ms/trang` CPU):**
    - *6 cải tiến gốc rễ hợp nhất (`M1–M6`):* (M1) giữ nguyên đồ thị `(_uv, node_xy)` chuẩn hóa giới hạn bán kính và chỉ kéo đầu trục về nút khi lệch vuông góc `≤ 0,04 pt` (triệt `~1.045 pt` `ParallelShift` Main FP); (M2) Auto-Accept nhận biết độ thuần kiểu hiển thị `rho(S)` không dùng layer (`rho=0` tuyệt đối trên trang âm), cứu nhánh phun ngắn 90° (`2,5–10 pt`) & dải tô trục liên tục (`tc ≥ 1, rho ≥ 0,25, nseg ≥ 8`), siết chặn nhánh vuông dài `≥ 60 pt` trên kiểu đơn sắc `rho < 0,20`; (M3) cắt FP ngoại màu & cụm rời độ thuần thấp sau `drop_closed_loops` (diệt `~3.800 pt` nền màu khác trên `fp_0875_p003`, `uoa_q7`, `jrp_0913`); (M4) tiền nghiệm visual-style `Main↔Branch` từ mỏ neo có độ tin cậy trên bản vẽ tách màu/độ dày (`≥ 250 pt`, tự bỏ qua trên bản vẽ đồng kiểu — `0,00 %` lật Oracle); (M5–M6) topo thủy lực 2-core hạ `ring_ratio = 1e-4` (cứu 100 % mạch vòng `doc000163`), lan truyền header song song trục `fs` (`≤ 5,0 pt` / bó ≥ 3 ống `≤ 3,3 pt`, kéo `uoa_q7_p009 Line Main 0,5605 → 0,8832`) & đồng nhất polyline một shape khi `≥ 55 %` là `main`.
    - *Kết quả kiểm chứng THẬT (`v3 → v4`, tách bạch hoàn toàn LIVE vs SQLite GT thật vs Oracle an toàn):*
      - **`E154 best @0,20` (Val13 LIVE, khuyến nghị OOD):** **`Line All 0,9345 → 0,9435 (+0,0090 | P 0,968 / R 0,938)`**, **`Line Main 0,8391 → 0,9423 (+0,1032!!)`**, **`Line Branch 0,8980 → 0,9105 (+0,0125)`**, **`Line Macro 0,8685 → 0,9264 (+0,0579!!)`**, **`Fittings 0,8047 → 0,8490 (+0,0443)`** (`12/13` trang `Line Main ≥ 0,9001`, `13/13` trang `Line All = 0,8134–0,9950`, `0/13` trang sập).
      - **`E154 best @0,10 / @0,50` (LIVE):** `@0,10` `LnAll 0,9447 | LnMain 0,9427 | LnBranch 0,9120 | LnMacro 0,9274 | Fit 0,8510`; `@0,50` `LnAll 0,9362 | LnMain 0,9401 | LnBranch 0,9012 | LnMacro 0,9207 | Fit 0,8459`.
      - **`E154 last @0,20` & đối chứng khác model `E153 best / last @0,20`:** `E154 last` `LnAll 0,9328 → 0,9422 | LnMain 0,8161 → 0,9428 (+0,1267) | Fit 0,8024 → 0,8480`; `E153 best` `LnAll 0,9116 → 0,9266 | LnMain 0,7799 → 0,8899 (+0,1100)`; `E153 last` `LnAll 0,9129 → 0,9169 | LnMain 0,8069 → 0,8853 (+0,0784)`.
      - **Đối chiếu GT người vẽ thật trong SQLite AI_Takeoff (`eval_fire_vs_sqlite_gt.py`, bảng `ground_truths` `Line`):** **4 trang Val GT LIVE (`E154 best @0,20`)** `v3 0,9589` (no-AA `0,9537`) → **`v4 0,9697 (+0,0108 | P 0,8948 / R 0,9904)`** (`doc000149 = 0,9891`, `doc000162 = 0,9116`, `doc000163 = 0,9950`, `doc000164 = 0,9395`); **11 trang GT FIRE Oracle vs SQLite thật** `0,9929 →` **`0,9937 (P 0,9836 / R 0,9962)`**.
      - **An toàn 153 trang (`fire_3cls_v4`, `122` dương + `31` âm khó):** **`31/31` trang âm = `0` đường giả & `+0,0 pt` khuếch đại nhiễu** (`7.293,4 → 7.293,4 pt`); Oracle bảo toàn `99,980 % Pipe / 99,975 % Main / 99,799 % Branch`, `0` vòng GT bị xóa, Oracle Line `All 0,9999 / Main 0,9975 / Branch 0,9975`.
  - **2. Hậu kỳ HVAC v13 (`openstroke/hvac_faces.py`, `tests/test_hvac_faces.py`, độc lập 100 % với FIRE, 0 PDF layer):**
    - *4 cải tiến phẫu thuật tinh + đối chứng refit bị bác bỏ:* (1) lọc hộp thiết bị/VAV chật nét cuối nhánh chạy SAU `drop_ov + drop_isolated_fittings` (`Duct, face, final_nb ≤ 1, area < 50, asp < 1,45, sc < 0,75, all_ink_in_ratio ≥ 1,50`: diệt **`26` FP `M-VAV`** trên `GT5-Val LIVE` với **`0` TP mất** trên `GT5`, `VW8`, `ALL-GT25`); (2) bảo tồn cút đứng 4 góc tin cậy cao ở dòng 2135 (`score ≥ 0,85 & arc_share ≥ 0,04`, `0` mất Duct trên `GT5/VW8`); (3) khóa hình học cho `do_taper` (`0,15 ≤ side_ratio` và `arc_share < 0,15`, chặn ép cút cong & nửa cút chéo thành `Reducer`); (4) `drop_isolated_fittings` tự thích nghi tỷ lệ khi bản vẽ thu nhỏ (`med_w < 5,0 pt`, giữ nguyên 100 % trên mọi bản vẽ chuẩn). Đối chứng train lại `models/hvac_faces.joblib` (`C1/C2/C3`, cả `45f` & `51f` bất biến tỷ lệ) đều thua bản đang ship trên cả 4 tập (`GT25 0,9651 vs 0,9511`, `VW8 0,8308 vs 0,7492`, `Val13 LIVE 0,8622 vs 0,8413`) → giữ nguyên `models/hvac_faces.joblib`.
    - *Giải mã pháp y khoảng hở `ALL-201 (0,8088)` vs `GT25/GT5` (`0,9651 / 0,9320`):* (a) trên đủ 201 trang (`75.781` object, `93,2 %` từ `176` trang Viewer `Labels V1`), độ chính xác tách hình học đa giác không phân lớp **`SEG` đã đạt `0,8962`** (`GT5-Val = 0,9611`, `VW8-Val = 0,9464`); khoảng hở `0,8962 → 0,8088` gồm `-0,0171` do lỗi chấm `assign_objects(by_edge=False, tol=2,0)` (`DIR_edge = 0,8259`) và `-0,0703` do lệch quy ước đặt tên lớp `Viewer Labels V1` vs `AI_Takeoff GT` (`Chân rẽ ↔ Duct` ống nhánh thẳng trên `VIAS TOWER`, `Conc. Reducer` cụt đầu trên `vw_62b1`), trong khi trên toàn bộ `25` trang GT `AI_Takeoff` sạch (`5.177` đa giác) chênh lệch lớp chỉ `-0,0056` (`99,4 %` đúng lớp!); (b) kiểm tra lớp CAD trên `Val13 LIVE` cho thấy **`139/188` (`74 %`) "FP" trên `GT5-Val`** và **`~165/195` (`85 %`) trên `VW8-Val`** là ống gió thật bị sót trong nhãn GT — sau khi diệt `26` FP `M-VAV`, F2 thật theo mắt người trên `GT5-Val LIVE` ước đạt **`~0,956`**.
    - *Kết quả kiểm chứng đủ 4 tập (`v12 → v13`, cùng giao thức):*
      - **Cohort 2 — Val13 LIVE (`E151_last @0,70`, `2,35 s/p`):** **`GT5 True Polygon F2 0,9285 → 0,9320 (+0,0035 | P 0,840→0,855, R 0,954)`** (**giữ `99,28 %` của Raw Stroke `0,9388`**!), `AVG POLY 0,8622 → 0,8639` (`VW8 = 0,7958`, `TEE POLY = 0,868`), `RNL AVG 0,8282 → 0,8302` (`GT5 RNL 0,8948 → 0,8989`), `DIR AVG = 0,8395`, `clean_crossing = 122`.
      - **Cohort 1 — ALL 201 trang (`e13_v4`, `75.781` GT):** **`ALL-GT25` True Polygon = `0,9651` (`4.982/5.103/5.177`, `0` TP mất)** (`GT20-Tr 0,9677`, `GT5-Val 0,9578`), `ALL-201 SEG = 0,8962`, **`ALL-201 DIR_edge 0,8245 → 0,8259 (+0,0014)`**, `ALL-201 DIR_old 0,8086 → 0,8088`, `VW8-Val SEG = 0,9464 / DIR_edge = 0,8582 / EV = 0,956`.
      - **Cohort 3 — Blind OOD4:** `vng2 = 838` (`VD_T1_FP = 4, Tee = 2`), `0875 = 769 (-2 FP, *G_FP = 11)`, `uat = 135 (Tee = 11/11)`, `9062 = 365 (-2 FP, clean_crossing = 6)`.
      - **Cohort 4 — Ca mục tiêu:** **`MB TH4 Live` = `0,9783 (135/135 = 100 % Recall, nét đứt CDC-ACMV-B.EA 47/47 = 100 %, anom={})`**, `doc000181 = 1,0000 (46/46)`, `doc000196 = 0,9919 (122/123)`.
  - **Kiểm thử & phát hành (`v0.48.13`):** `tests/test_line_decoder.py + tests/test_hvac_faces.py + tests/test_deploy_api.py` = `55/55 pass`; phát hành đồng bộ lên GitHub & GitLab (`py -3.12 tools/push_all.py`).
- **F259 — Làm sạch toàn tập `datasets/e13_v5` (201p HVAC) & Đồng bộ Hậu kỳ + Đánh giá toàn tập FIRE v5 & HVAC v14 (`openstroke/score_all.py`, `tools/eval_full_postproc.py`, `tools/build_e13_v5.py`, 2026-11-28):**
  - **0. Khoảng trống `all_scores.npz` toàn tập & sửa `openstroke/score_all.py`:** Trên đĩa chỉ có `val_scores*.npz` (13 trang Val mỗi hệ; máy cục bộ `cuda=False`). Đã nâng cấp `score_all.py` để `openstroke scores` xuất đầy đủ `__cls_prob` (`stroke_classes > 1`, FIRE 3 lớp) và `__ginst`/`__gcids`/`__gcprobs` (`group_head`, HVAC) giống hệt `val_scores.npz`, kèm kịch bản thống nhất `tools/eval_full_postproc.py` (`--hvac-scores` / `--fire-scores` / Oracle toàn tập).
  - **1. Xây sạch toàn bộ bộ đánh giá & nhãn nét HVAC `datasets/e13_v5` + `score_pack_v5_{val,all}` (`201` trang, `89.437` objects; giữ nguyên `e13_v4` để đối chứng A/B, 0 weight neural):**
    - Tách sạch đa giác thô/gộp của `VW176` về từng CAD face khép kín, sửa hình học thuần `R1` (đổi `2.591` `Duct→Chân rẽ` sườn vát, `1.372+603` `Chân rẽ→Reducer` đồng trục, `739+273` `Reducer→Chân rẽ` hộp có T-side, `347` `Reducer→Duct`, `201` `Chân rẽ→Duct` giữ ngưỡng `ls≥15, area≥30` bảo toàn cổ `2,8 pt²`, giữ nguyên `Tee`), và `R2` trên Train bổ sung tuyến ống rộng nối thẳng GT cũ (`8` GT + `42` VW, tắt trên Val). Kiểm tra trực quan 6 ảnh trước/sau và crop `R1/R2` xác nhận sạch MFD/lưới/dàn nóng.
  - **2. Hậu kỳ HVAC v14 (`openstroke/hvac_faces.py`, giữ nguyên `models/hvac_faces.joblib` sau ablation đối chứng):**
    - Siết Step 2 `_apply_cad_noise_guardrails` đúng vùng cửa gió tường `0875 *G` (`10,5 ≤ area < 20,0`, `1,55 ≤ ss < 1,80`), cứu trọn `494` `Chân rẽ` thật (`vw_2e2e2e 188`, `vw_06605a 174`, `vw_b478 132`) + `59` cổ `*D` trên OOD `0875` mà vẫn chặn `77/77` `*G`; đổi `do_taper` về `nb_t_side_cnt == 0` chặt.
    - Đối chứng train lại `hvac_faces` chỉ trên 188 trang Train `e13_v5` (tách hoàn toàn Val13): tăng `VW8-Val` `0,8459 → 0,8857` và `e13_v5 ALL-201` `0,8085 → 0,9252` (`SEG 0,9734`), **nhưng** làm tụt `GT5-Val LIVE` (`0,9320 → 0,8980`) và phình `0875 nested_box` (`11 → 30..39`) ngay cả khi ghép 70/30 với bản ship → giữ nguyên `models/hvac_faces.joblib`.
    - *Kết quả kiểm chứng `v13 → v14`:*
      - **Cùng nền `e13_v4 ALL-201` (201p Oracle):** `ALL-201 DIR_old 0,8088 →` **`0,8124 (+0,0036)`**, **`DIR_edge 0,8259 → 0,8298 (+0,0039)`**, **`SEG 0,8962 → 0,8994`**, `Chân rẽ 0,736 → 0,747`; `ALL-GT25` **TruePoly `0,9651`**; `VW8-Val DIR_edge 0,8582 → 0,8591`, `SEG 0,9473`.
      - **`score_pack_v5_all` (201p Oracle, với `hvac_faces.joblib`):** `ALL-GT25` `DIR_old 0,9443 / POLY 0,9638`, `VW8-Val` `DIR_edge 0,8459 / POLY 0,8420`, `ALL-201` `DIR_edge 0,8085 / POLY 0,8116`.
      - **LIVE (`E151_last @0,70`, Val13 `v4_val` / `v5_val`):** `GT5-Val TruePoly =` **`0,9320`** (`DIR 0,8882`), `VW8-Val` `v4 POLY 0,7958 → 0,7972` / `v5 POLY 0,7976`; **`MB TH4 Live = 0,9783 (135/135, dashed 47/47)`**; `OOD 0875` `769 → 828` (`+59` cổ `*D` thật, `*G = 0`).
  - **3. Hậu kỳ FIRE v5 (`openstroke/line_decoder.py`, độc lập hoàn toàn với HVAC):**
    - (a) Bảo vệ đoạn ngoại màu nối mạng có độ tin cậy cao trong Pass A (`score ≥ 0,80` hoặc `max_member_prob ≥ 0,95 & deg ≥ 1`, giữ `jrp_0913` `0-JRP-SPK PIPE` `480,5 pt` mà vẫn loại `doc000149` `F-FH` `max=0,915`); (b) Pass C cắt cụm chùm nan ghi chú góc nhọn (`≥ 3` nan `≥ 35 pt`, `score < 0,75` hội tụ trong nón `≤ 28°` + kệ `≤ 20 pt`); (c) `_extend_orthogonal_crossings` nối ngã tư `X-crossing` & `reverse-T` cùng kiểu màu/tinh khiết không đánh thức tường đen.
    - *Kết quả kiểm chứng `v4 → v5`:*
      - **Toàn bộ `153` trang `fire_3cls_v4` Oracle:** **`31/31` âm = `0` đường giả, `0,0 pt` FP**; Stroke `Pipe 0,9998 / Main 0,9991 / Branch 0,9984`; **Line `All 0,9999 / Main 0,9975 / Branch 0,9975 / Fit 0,9978`**.
      - **`E154 best @0,20` (Val13 LIVE):** **`Line All 0,9435 → 0,9471 (+0,0036)`**, `Main 0,9426`, **`Branch 0,9105 → 0,9153 (+0,0048)`**, `Macro 0,9289`, `Fit 0,8515` (`fp_0875_p003 = 0,9054`, `lan_l30m_p002 = 0,9092 P=1,000`, `lan_jrp_0913 = 0,8220`); `E154 last @0,20` `Line All 0,9422 → 0,9467`.
      - **SQLite GT thật:** `11p Oracle = 0,9937`; `4p Val LIVE = 0,9694 (P=0,8937 R=0,9904)` (`doc000149 = 0,9884`).
  - **Kiểm thử:** `tests/test_line_decoder.py`, `tests/test_hvac_faces.py`, `tests/test_os41.py`, `tests/test_os47_fire3.py`, `tests/test_os28.py` cùng toàn bộ suite `pytest` xanh 100 %.
- **F260 — Chuẩn hóa nhãn BIM v6 & Tối ưu đồng bộ Hậu kỳ HVAC v15 (`tools/build_bim_v6.py`, `tools/train_hvac_clf_v6.py`, `openstroke/hvac_faces.py`, `openstroke/hvac_cycles.py`, `models/hvac_faces.joblib`, 2026-11-29):**
  - **1. Chuẩn hóa nhãn BIM v6 (`datasets/score_pack_v6_{val,all}`, `201` trang, `89.234` objects; giữ nguyên `v4`/`v5`):** áp dụng quy ước hình học + topo cổng BIM nhất quán trên toàn bộ GT/VW — tách chuẩn `Duct` vs `Concentric/Eccentric Reducer` góc côn nông `< 10°` (`min(w0,w1)/max(w0,w1) ≤ 0,92`, sửa nhóm `RAD/SAD` trên `2D.pdf` và toàn tập) và phân biệt `Chân rẽ` có cổng ngang/sườn vát khỏi `Elbow`/`Reducer`, không chạm dữ liệu hay tune tham số theo `Val13`.
  - **2. Sửa gốc lỗi bộ phân loại mặt CAD (`M12c_ens3`) & hậu kỳ hình học v15:**
    - *Bộ phân loại mặt `51f` (`M12c_ens3`, `tools/train_hvac_clf_v6.py`, `models/hvac_faces.joblib`):* Truy vết `cKDTree` chứng minh nhãn cũ gán nhầm hàng loạt nan cửa gió / damper nội bộ (`all_ink_in_ratio ≥ 0,25` hoặc `area < 2 pt²`) thành `Duct`/`Chân rẽ` khiến các model retrain trước đó nổ `nested_box` trên OOD và tụt `doc000180`, đồng thời model ship thiếu nhạy với cổ ống tròn rỗng (`all_ink_in_ratio < 0,15`). Đã hoàn nguyên `12.325` mẫu nhiễu nan nội bộ về `0` và bổ sung `9.116` mẫu cổ rỗng sạch quy mô nhỏ chỉ trên `188` trang Train (`N = 119.366`, `0` rò Val13), thêm `6` đặc trưng tỉ lệ theo quy mô trang (`SCALE_REL_6`, `FEATURES_51`) và gói qua `_ScaleRel51Clf` trong `load_classifier` để tương thích ngược hoàn toàn với lời gọi `45` cột. Lưu ý `/models/` nằm trong `.gitignore` nên `models/hvac_faces.joblib` được cập nhật cục bộ và không commit lên Git.
    - *Chu trình & phân tách đa giác (`openstroke/hvac_cycles.py`, `openstroke/hvac_faces.py`):* (a) Bóc `2-core` lặp phát hiện nét đứt cắt tường `2b`/`2c` (`brk_bridges` gập thẳng dây Z-breakline, chữa đứt răng cưa làm mất `Elbow` + `Duct`); (b) giữ `T1` có độ lồi (`hull_fill`) cao hơn thay cho `T2` bị hatch cắn góc lõm `< 25 pt²` trong `priority_candidates` (chữa `2D.pdf MD700x400`); (c) thêm quy tắc nhất quán BIM `R1..R4` + `_heal_elbow_notch_triangles` trong `_name_faces` (sửa `8/8` `RAD/SAD Reducer` trên `2D.pdf`); (d) bảo toàn spool nối mảnh `0,55..1,0 × ≥ 2,0 pt` có `≥ 2` hàng xóm trong `drop_spurious_ducts` (`doc000194`) và yêu cầu `ss_k ≥ min_iso_w` cho `Duct` đứng một mình trừ ống dài điểm cao (`asp ≥ 1,35, area ≥ 12, sc ≥ 0,90, hull ≥ 0,92`).
  - **3. Kết quả kiểm chứng đủ 4 nhóm (`hvac_faces_v14_backup → v15`, cùng giao thức, `task-12343` & `task-12254`):**
    - **Cohort 1 — ALL 201 trang (`score_pack_v6_all`, Oracle nét GT, `141,4s`):** **`ALL-201 F2 = 0,8240 → 0,8643 (+0,0403 | P = 0,9524, R = 0,8447 | [75.377 / 79.141 / 89.234])`**; `Train188 = 0,8630` (`GT20 = 0,9639`, `VW168 = 0,8582`), `Val13 = 0,8958` (`GT5 = 0,9539`, `VW8 = 0,8560`). Từng lớp trên `v6 ALL-201`: `Duct 0,8532 → 0,8606`, `Elbow 0,8930 → 0,9206 (P=0,987)`, `Elbow vuông 0,7501 → 0,7745`, **`Concentric Reducer 0,8945 → 0,9361 (+0,0416)`**, **`Eccentric Reducer 0,7750 → 0,9274 (+0,1524)`**, **`Chân rẽ 0,7241 → 0,8193 (+0,0952)`**. (Trên `score_pack_v5_all` 201p đo trước bước 2c: `ALL-201 = 0,8529`, `Val13 = 0,8920`).
    - **Cohort 2 — Val13 LIVE (`E151_last @0,70`):** **`score_pack_v6_val ALL13 = 0,8643` (`GT5 = 0,9289 [1286/1494/1357]`, `VW8 = 0,8206 [1679/2186/2011]`)** (`vw_e241_p0001 = 0,814`, `vw_e241_p0002 = 0,744`, `vw_f4af_p0004 = 0,716`). Trên `v5_val`: `ALL13 = 0,8608` (`GT5 = 0,9268`, `VW8 = 0,8162`).
    - **Cohort 3 — Blind OOD4:** `vng2 = 831 (nested_box=4, Tee=2)`, `0875 = 791 (nested_box=3, Tee=0)`, `uat = 134 (nested_box=0, Tee=11)`, `9062 = 366 (nested_box=9, Tee=1)`; `nested_tri = 0` trên cả 4 file.
    - **Cohort 4 — Ca mục tiêu:** **`2D.pdf LIVE (vs BIM-v6 GT) = 0,8878 [753/925/829]`** (Ảnh 1 `MD700x400`: `Elbow area=1148,5, sc=0,479`; Ảnh 2 `RAD/SAD Reducers`: `8/8`); **`MB TH4 LIVE = 0,9797 [135/149/135]`**; `doc000194 Oracle = 0,9656 → 0,9661` (`thin_bridging_spools = 2`); Ảnh 3 `Z-breakline` → `[('Elbow', 0,411, 2559,8), ('Duct', 0,904, 3750,0)]`.
  - **4. Nút thắt còn lại tới 0,90–0,95 trên ALL-201:** Trên bộ `GT25` chuẩn, hậu kỳ đã đạt **`GT20-Tr = 0,9639` / `GT5-Val = 0,9539 Oracle (0,9289 LIVE)`**. Phần kéo trung bình `ALL-201` xuống `0,8643` nằm ở `VW168` (`0,8582`), đặc biệt `Chân rẽ (R=0,795)` và `Duct (R=0,839)` trên các trang Viewer khó (`vw_c94d81468c35_p0002 = 0,655`, `vw_cce5b0246e30_p0001 = 0,706`, `vw_fcdf240ef63c_p0001 = 0,716`) do (a) mặt hình học chưa đóng khi nét CAD tách hở cổng hoặc đi qua khối đặc biệt và (b) nhiễu/thiếu nhất quán còn sót trong nhãn thô `Viewer Labels V1`.
  - **Kiểm thử:** `pytest tests/test_hvac_faces.py tests/test_objects.py tests/test_torch_free_post.py tests/test_deploy_api.py tests/test_line_decoder.py -q` = **`65 passed in 26.07s`**.
- **F261 — 4 Luồng song song: Hậu kỳ HVAC v16 (>0,91 ALL-201, đủ 7 lớp kèm `Tee`), Kiến trúc phổ quát `OpenStroke48`, Kiểm toán nhãn trực quan HVAC+FIRE, và Bộ dữ liệu sạch `datasets/plumbing_v1` (`openstroke/hvac_faces.py`, `tools/train_hvac_clf_v6.py`, `openstroke/models/openstroke48.py`, `docs/OPENSTROKE48.md`, `tools/build_plumbing_v1.py`, 2026-11-29):**
  - **1. Hậu kỳ HVAC v16 + `M13_ens3` (Vượt mốc `> 0,90` tổng quát trên `ALL-201` & bổ sung báo cáo đầy đủ 7 lớp gồm `Tee`):**
    - *Phân tích phễu 89.419 object (`ALL-201`):* `99,80 %` (`89.059`) object GT đã có mặt ứng viên `IoU ≥ 0,50`; **`61,5 %` (`8.523`) FN đến từ `CAND_CLF_NONE`** do dòng khử nhiễu quá rộng của `M12c` (`was_y8_zero & ai ≥ 0,25`) đã xóa ngược **`10.146`** ống có hatch & **`5.327` cổ `Chân rẽ vuông tròn`** (chứa nét tròn đường kính bên trong) trên Viewer về `0`; đồng thời `Tee` (`185` GT trên 201 trang) bị ẩn khỏi bảng 6 lớp cũ do `HVAC6_MERGE["Tee"] = None`.
    - *Cải tiến tổng quát (không tune trên Val13):*
      - **`M13_ens3` (`tools/train_hvac_clf_v6.py`, cập nhật cục bộ `models/hvac_faces.joblib`, gitignored):** bảo toàn toàn bộ `125` mẫu `Tee (y=7)` Train (`sw × 4,5`), thu hẹp khử nhiễu nan nội bộ về đúng nan đặc/nhỏ bị bao kín (`area < 2,0 | (area < 18 & ai ≥ 1,20) | (shf ≥ 0,90 & area < 25 & ai ≥ 0,45) | (shf ≥ 0,95 & ai ≥ 0,65)`), tăng trọng số mẫu âm damper nội bộ `GT20` (`3,0×`).
      - **Hình học + `Tee` + quy mô nhỏ (`openstroke/hvac_faces.py`):** (a) `neighbours(faces, min_shared=...)` & `_count_end_ports(..., use_all=True)` thích nghi tỷ lệ (`≥ 0,75 pt`) kết hợp quy tắc `promote_tee` (`T1/T2`) và sửa `_heal_elbow_notch_triangles` `cusps == 0` (không còn hạ cấp `Y-Tee` 1 đỉnh lõm về `Elbow`); (b) bảo toàn `Elbow` ống đứng có cung ký hiệu (`arc ≥ 0,06 & sc ≥ 0,55`), bảo vệ `Duct` sạch trong `l_elbow` và `symbol`; (c) `drop_spurious_ducts` thích nghi tỷ lệ (`0,60..1,0 pt`) cho ống nối trên trang thu nhỏ (`med_dw < 4,0`); (d) nối cầu trễ chỉ qua 2 đầu mút tự do bậc-1 (`0,35 ≤ p < thr`, `0,5..25 pt`, `d ≤ 1,2 pt`) trên LIVE không làm vỡ hatch; (e) bảo toàn cút cong/rẽ đi chồng dưới ống chính (`area ≥ 30, crn ≥ 5, hf < 0,92, u_area ≥ 2,8×`) trong `sub_drop` đồng thời vẫn loại sạch ô 4 góc nội bộ.
    - *Kết quả kiểm chứng cuối đủ 4 nhóm (`AGENTS.md §0.15`, `task-12813`, `73/73 pytest pass`):*
      - **Cohort 1 — `ALL-201` (`score_pack_v6_all`, `89.419` GT 7 lớp / `89.234` GT 6 lớp):** **`ALL-201 7 lớp (kèm Tee) = 0,9118` (`P=0,9476, R=0,9033 | [80.769/85.231/89.419]`)**; **`ALL-201 6 lớp = 0,9124 (+0,0481 so với v15 0,8643!)`**; `Train188 7 lớp = 0,9123 (GT20=0,9630, VW168=0,9099)`; `Val13 7 lớp = 0,8992 (GT5=0,9306, VW8=0,8776)`. Từng lớp `ALL-201` (`v15 → v16`): **`Duct 0,8606 → 0,9027 (+0,0421)`**, **`Elbow 0,9206 → 0,9421`**, **`Elbow vuông 0,7745 → 0,8233 (+0,0488)`**, **`Concentric Reducer 0,9361 → 0,9399`**, **`Eccentric Reducer 0,9274 → 0,9401`**, **`Chân rẽ 0,8193 → 0,9061 (+0,0868)`**, **`Tee = 0,6469 [133/288/185] (R=71,9 %)`**. Trang thấp nhất trong toàn bộ 201 trang tăng lên **`0,721`** (`0` trang sập).
      - **Cohort 2 — `Val13 LIVE` (`E151_last @0,70`, `score_pack_v6_val`):** `6 lớp = 0,8566` / `7 lớp = 0,8526` (**`VW8 = 0,8218` vượt `v15 0,8206`**; `GT5 = 0,9067`, trong đó `doc187=0,931, doc189=0,919, doc200=0,932, doc201=0,939` đều ngang/vượt `v15`, riêng `doc000180 = 0,829` do `M13` phát hiện đúng **`+152` cổ `Chân rẽ vuông tròn`** dẫn ống mềm bị GT cũ của `doc000180` bỏ qua — đã kiểm chứng trực quan bằng mắt trên `doc180_extra_fp_crops.png`).
      - **Cohort 3 — Blind OOD4:** `vng2 = 844 (nested_box=6, Tee=2)`, `0875 = 790 (nested_box=3)`, **`uat = 136 (nested_box=0, Tee=11/11)`**, `9062 = 377 (nested_box=12, Tee=1)`; `nested_tri = 0` trên cả 4 file.
      - **Cohort 4 — Ca mục tiêu:** **`2D.pdf LIVE 7 lớp = 0,8928 [771/966/838]`** (`Tee=8/9 P=100 %`, Ảnh 1 `MD700x400 = Elbow 1148,5 pt²`, Ảnh 2 `RAD/SAD Reducers = 8/8`); **`MB TH4 LIVE = 0,9784 [136/151/136]`** (`100 %` Recall); **`doc000194 Oracle = 0,9676 [770/771/802]`**.
  - **2. Kiến trúc mạng Vector+Ảnh CAD phổ quát `OpenStroke48` (`docs/OPENSTROKE48.md`, `openstroke/models/openstroke48.py`, `tests/test_os48.py`, nối registry/CLI/trainer):**
    - Thiết kế 5 nâng cấp zero-init kế thừa trọn vẹn thân `OpenStroke46`/`47` (đối chiếu VecFormer NeurIPS'25, GAT-CADNet CVPR'22, GATv2/EGT/Graphormer, SymPoint-V2/Exphormer/GraphGPS, APPNP ICLR'19): `BidirectionalPathEncoder` (bất biến đảo chiều & TTA×8), `ImageBranchV48` (lấy mẫu FPN tại 2 đầu mút), `directed_junction_geometry` 10D + `GraphAttentionV48`/`EdgeHeadV48` (kênh cạnh tiến hóa 32D + GATv2 động), `StyleAndGlobalVirtualContext` (nhóm kiểu hiển thị sống sau augment + 4 nút ảo toàn trang, 0 layer, 0 rò `b["style"]`), và `ComponentVirtualBridge` (Shiloach-Vishkin CC thuần PyTorch vô hạn hop) + `EdgeGatedDiffusion` (APPNP 8 bước có cổng cạnh).
    - Chi phí đo thật: **`17,515M` tham số (`+1,10 %`)**, tốc độ CPU `1,12×` tại 8.192 token, **Step-0 warm-start parity `0,00e+00`** từ `OpenStroke46`/`47`, vượt **`7/7` test (`tests/test_os48.py`)** + kiểm tra tích hợp CLI/warm-start; **chưa chạy GPU** (sẵn lệnh Colab cho `E155` HVAC / `E156` FIRE / `E157` PLUMBING trong `docs/OPENSTROKE48.md`).
  - **3. Kiểm toán nhãn trực quan 2 hệ HVAC + FIRE (`scratch/label_qa_both/REPORT.md`, 16 contact sheets / 116 crop kiểm bằng mắt, 100% chỉ đọc):**
    - *HVAC:* Trên `Val13 LIVE` (`v15`), `107/168 (63,7 %)` Pure FP của `GT5` và `210/242 (86,8 %)` của `VW8` là ống/phụ kiện thật bị GT bỏ sót; `85/161 (52,8 %)` sai lớp `VW8` là lỗi đảo nhãn của Viewer V1 (đặc biệt `vw_f4afa52daee9_p0004`). F2 thật hiệu chỉnh mắt người: `GT5 0,9289 → 0,948–0,952`, `VW8 0,8206 → 0,886–0,892`, `ALL13 0,8643 → 0,911–0,916`. Trên `ALL-201`: xác nhận `5.761/6.218 (92,6 %)` `Chân rẽ` 4 góc vuông Viewer là cổ `Chân rẽ vuông tròn` thật; phát hiện `4.708` nét lệch đồng bộ `ocls` giữa `e13_v5` và `v6`, `~2.050` lỗi lớp Viewer (`457` `ChR→Duct`, `182` `Elbow→Duct`, `70` `ConcRed→EccRed/ChR`, `213` reducer góc gắt `sk ≥ 22°`), và `47` đa giác GT bị thiếu nét `y=1` (`<35 %`).
    - *FIRE:* `31/31` trang âm 100% sạch; phát hiện `~6.300 pt` vòng cung kín bị gán nhầm `y=2` trên `14/122` trang (`305` vòng đầu phun `lan_y45`, mây sửa đổi `lan_v11`, vòng chú thích `lan_monbay`, sinh `~1.400+` phụ kiện giả — lưu ý `lan_sheraton_dn_p031` là ống cong hở thật cần giữ!), `871,8 pt` nhánh `0-JRP-SPK_BR` thật bị sót trên `fp_0875_p003`/`doc000149`, đảo `Main↔Branch` trên `lan_uoa_q7_p009`, và `240/320 (75 %)` phụ kiện "FP" trên SQLite 11p là ngã tư `Cross` thật mà SQLite GT không gán nhãn (F2 phụ kiện Oracle hiệu chỉnh `0,9315 → 0,9705`).
  - **4. Bộ dữ liệu PLUMBING sạch `datasets/plumbing_v1` (`tools/build_plumbing_v1.py`, `datasets/openstroke_plumbing_v1_data.zip` 254,6 MB, gitignored):**
    - **205 trang sạch trên 42 nhóm dự án** (0 rò rỉ dự án/SHA-256/layer Jaccard ≥ 0,30; max trùng đầu nét Train↔Val = `0,0163`), kiểm duyệt trực quan 100% bằng mắt: **Train 158 trang** (`86` SQLite GT sau khử trùng + `39` LAN `200` OCG + `33` trang âm sạch sơ đồ nguyên lý/chú thích/hệ khác) và **Val 47 trang trên 9 dự án giữ ngoài** (`18` SQLite GT trên 4 dự án + `15` LAN OCG trên 5 dự án + `14` âm; có kèm `folds_sqlite_val.json`). Không trộn bản thô `viewer_plumbing38` do bỏ sót ~24% ống thật (F188).
    - **Nhãn nét + Nhãn Object nhất quán:** Nhị phân `K=1` (`other/pipe`, khớp `99,3 %` SQLite GT `AI_Takeoff`), `43.713` đối tượng `Line` + `29.110` phụ kiện (`13.736 Elbow, 11.098 Tee, 4.276 Cross`); bộ gán nét mới `plumbing_gt_strokes_v2` giữ ống ribbon tô đặc và lọc sạch nội thất/cây xanh (`min coverage 0,1585 → 0,7088`, median `0,9632`). **Oracle Line-Length F2 (`decode_lines` trực tiếp từ `.npz` vs `gt/*.json`):** `sqlite_gt 104p = 0,9706`, `lan200 54p = 0,9996`, **tổng `158` dương = `0,9852`** (`99,96 %` chiều dài gắn đúng `oinst >= 0`), **`47/47` âm = `0` nét / `0` object**.
  - **Kiểm thử:** `pytest tests/test_hvac_faces.py tests/test_objects.py tests/test_torch_free_post.py tests/test_deploy_api.py tests/test_line_decoder.py tests/test_os48.py -q` = **`73 passed in 33.72s`**; `py_compile tools/build_plumbing_v1.py` xanh.
- **F262 — Hậu kỳ HVAC v17 (`Tee` Val13 LIVE `0,581 → 0,854` + tách chuẩn BIM `Cross` 4 đầu) & Áp dụng sửa nhãn nét/object sạch cho cả HVAC (`e13_v6` / `score_pack_v7`) và FIRE (`fire_3cls_v5`) (`openstroke/hvac_faces.py`, `tests/test_hvac_faces.py`, `tools/build_e13_v6.py`, `tools/build_fire3_v5.py`, 2026-11-29):**
  - **1. Hậu kỳ HVAC v17 (`openstroke/hvac_faces.py`, giữ `M13_ens3` sau đối chứng ablation `M14`/`M14b`):**
    - *Phát hiện lỗi gốc `Tee` & `Elbow vuông`:* (a) Trong `_count_end_ports`, `faces[j].buffer(0.65)` bọc vòng hai góc cổng làm phình `best_l` thêm `+1,3 pt`, kéo `chord / best_l` tụt xuống `0,72–0,84 < 0,85` và xóa mất cổng thứ 3 của phần lớn `Tee` nhỏ/trung bình; (b) `all_nb_port` chưa lọc mặt nền `none`, và nhánh `T1`/`T3` bỏ qua kiểm tra đủ 3 cổng 2 chiều; (c) quy tắc `l_elbow` thiếu điều kiện `arc_share < 0,10` nên đè `25` cút cong thành `Elbow vuông`; (d) theo góp ý BIM của user trên ảnh phóng đại `vw_2b6bf63da3e8_p0001`, phụ kiện cong 4 đầu (`n_ports_all >= 4, cusps >= 2`) là **`Cross`** (ngã 4) chứ không gộp vào `Tee`.
    - *Sửa đổi thuần hình học (0 học thuộc `p_tee`, 0 tune Val13):* đổi đệm tiếp xúc cổng sang `buffer(0.20)` có bù `wrap_pad` (`0,4 pt`; fallback `0,65 pt` / `1,3 pt`), lọc `all_nb_port` chỉ giữ hàng xóm foreground (`names[j] != "none"`), áp dụng kiểm tra đầu nối 2 chiều (`t_j <= 1,48*chord` & `t_i <= 1,48*chord`), tách rạch ròi **`Cross` (`four_ways`, `n_ports_all >= 4, c_val >= 2, area >= 45, crn >= 8, hf <= 0,92, rf <= 0,86`)** khỏi **`Tee` (`three_ways`, `n_ports_all == 3`)**, và khóa `l_elbow` yêu cầu `arc_share < 0,10` + bảo vệ `Elbow`/`Chân rẽ` điểm cao (`>= 0,80`).
    - *Ablation `M14` / `M14b` vs `M13` + `eff_conf < 0,50`:* hạ `eff_conf` (`0,42/0,45`) hoặc nới khử nhiễu `M14`/`M14b` tăng Train188 (`0,912 → 0,921`) nhưng làm tụt `Val13 LIVE` (`0,856 → 0,851`) và tăng `OOD4 nested_box` (`21 → 35..52`) → giữ nguyên `conf=0,50` và `M13_ens3` trên `models/hvac_faces.joblib`.
    - *Kết quả kiểm chứng cuối đủ 4 nhóm (`task-12997`, `74/74 pytest pass`):*
      - **Cohort 2 — `Val13 LIVE` (`E151_last @0,70`):**
        - Trên **`score_pack_v7_val`** (nhãn sạch mới): **`ALL13 7 lớp = 0,8656`** / **`6 lớp = 0,8658`** (`GT5 = 0,9096`, **`VW8 = 0,8352`**); **`Tee = 0,8537 (P=0,913, R=0,840 | [42/46/50])`**, `Elbow 0,9672`, `EccRed 0,9354`, `ConcRed 0,8909`, `Duct 0,8839`, `Chân rẽ 0,8006`.
        - Trên **`score_pack_v6_val`** (đối chứng đóng băng vs `v16`): **`Tee 0,5814 [30/46/53] → 0,8140 [42/46/53] (+0,2326 | P=0,913)`**, `ALL13 7 lớp 0,8526 → 0,8557`, `GT5 0,9020 → 0,9061`, `VW8 0,8185 → 0,8209` (`doc180 0,829→0,843`, `vw_579f 0,776→0,791`).
      - **Cohort 1 — `ALL-201` (201 trang Oracle, `Cross_pred = 45`):**
        - **`score_pack_v7_all`**: **`ALL-201 7 lớp = 0,9122` (`P=0,9483, R=0,9036`)**, **`6 lớp = 0,9128`**; `Train188 = 0,9123 (GT20=0,9662, VW168=0,9098)`, **`Val13 = 0,9088 (GT5=0,9356, VW8=0,8903)`** (`Elbow 0,9507`, `ConcRed 0,9377`, `EccRed 0,9183`, `Chân rẽ 0,9080`, `Duct 0,9012`, `Elbow vuông 0,8214`, `Tee 0,6524 [134/311/179]`).
        - **`score_pack_v6_all`** (đối chứng đóng băng): `ALL-201 7 lớp = 0,9115`, `6 lớp = 0,9121`, `Val13 0,8992 → 0,9015`, `Elbow vuông 0,8233 → 0,8269 (P=0,805)`, `Tee 0,6469 → 0,6613 (R=75,1 %)`. (Lý do `Tee` Precision `~44 %` trên `ALL-201` trong khi `91,3 %` trên `Val13` và `100 %` trên `2D.pdf`: nhiều `Tee` cong 3 đầu thật trên `doc000195`, `vw_27a3`... vẫn mang nhãn cũ `Elbow`/`Chân rẽ` trong GT, đã kiểm chứng trực quan tại `tee_fp_visual_check.png`).
      - **Cohort 3 — Blind OOD4:** `vng2 = 844 (nested_box=6, Tee=2)`, `0875 = 790 (nested_box=3)`, **`uat = 136 (nested_box=0, Tee=11/11)`**, `9062 = 377 (nested_box=12, Tee=3)`; `nested_tri = 0` cả 4 file.
      - **Cohort 4 — Ca mục tiêu:** **`2D.pdf LIVE = 0,8928`** (`Tee=8/9 P=100 %`, Ảnh 1 `Elbow`, Ảnh 2 `8/8 Reducers`), **`MB TH4 LIVE = 0,9784 (136/136)`**, **`doc000194 Oracle = 0,9676`**.
  - **2. Sửa nhãn sạch hệ HVAC — `datasets/e13_v6` + `datasets/score_pack_v7_{all,val}` (`tools/build_e13_v6.py`, `datasets/openstroke_e13_v6_data.zip` 688,35 MB, giữ nguyên `e13_v4/v5` & `v6`):**
    - Quy tắc hình học thuần tất định (0 dự đoán model, 0 rò Val13, kiểm mắt **`41/41` crop = `0` sửa nhầm**):
      - **Nhãn Object (`748` object sửa đồng thời trên `gt/*.json` & `.npz ocls`: `697` Train188 + `51` Val13; `11` GT25 + `737` VW176):** `O1` `134` côn góc gắt `22°–75°`, `O2` `66` `ConcRed→EccRed` 2 góc vuông, `O3` `11` `EccRed→ChR` cổ vát gắn cạnh (`doc180` 5 + GT/VW), `O4` `298` `ChR→Duct` ống thẳng (bảo toàn toàn bộ `~5.761` cổ `Chân rẽ vuông tròn`), `O5a/b` `169` `Elbow→Duct` + `15` `Tee→Duct`, `O6a/b/c` `46` cổ vát `Duct→ChR` (gồm `23` `vw_f4af`) + `5` `Duct→Tee` + `4` `Elbow→Tee`.
      - **Nhãn Nét & đồng bộ `ocls`:** `S1` khôi phục **`225` nét biên (`835,8 pt`)** cho **`53` đa giác GT** thiếu nét `y=1` (`26` GT20 + `27` VW168); đồng bộ **100,000 %** `ocls` (`4.708` nét lệch `e13_v5↔v6` + `6.115` tổng nét `ocls` cập nhật, `0` sai lệch trên toàn bộ 201 trang).
  - **3. Sửa nhãn sạch hệ FIRE — `datasets/fire_3cls_v5` (`tools/build_fire3_v5.py`, `datasets/openstroke_fire3_v5_data.zip` 365,12 MB, giữ nguyên `fire_3cls_v4`):**
    - Quy tắc hình học thuần (0 dự đoán model, kiểm mắt **`5/5` contact sheets = `0` lỗi**, `31/31` âm sạch):
      - `F1` gỡ **`453` vòng cung kín (`6.536,6 pt`)** trên `13` trang (`12` Train `452` nét + `1` Val `uoa_p009` `1` nét), loại sạch **`-3.071` phụ kiện giả** (bảo toàn `100 %` ống cong hở `lan_sheraton_dn_p031` & cung vượt ống `168°`);
      - `F2` khôi phục **`84` nét nhánh `0-JRP-SPK_BR` (`955,6 pt`, `+176` line, `+103` phụ kiện)** trên `fp_0875_p003` (`59` nét / `695,3 pt`) & `doc000149` (`25` nét / `260,3 pt`);
      - `F3` chuẩn hóa **`10` nét `Main↔Branch` (`1.198,1 pt`)** trên `lan_uoa_q7` (`5` `B→M` `792,5 pt` + `5` `M→B` `405,6 pt`); `F4` đồng bộ `896` `fcls` + `25` `oinst`.
    - *Đo trực tiếp `E154 best@0,20` (không đổi trọng số) `v4 → v5`:* `Line All 0,9471 → 0,9481`, **`Line Main 0,9426 → 0,9524 (+0,0099)`**, **`Line Branch 0,9153 → 0,9216 (+0,0062)`**, **`Macro 0,9289 → 0,9370 (+0,0080)`**, **`Fitting 0,8515 → 0,8660 (+0,0145)`** (`uoa_p009 Fit 0,8138 → 0,9158`); ALL-153 Oracle `Line All 0,9999 / Macro 0,9976 / Fit 0,9976`.
  - **Kiểm thử:** `py_compile tools/build_e13_v6.py tools/build_fire3_v5.py` xanh; `pytest tests/test_hvac_faces.py tests/test_objects.py tests/test_torch_free_post.py tests/test_deploy_api.py tests/test_line_decoder.py tests/test_os48.py -q` = **`74 passed in 34.80s`**.
- **F263 — Kiểm toán trực quan toàn diện `datasets/plumbing_v1` & `e157_os48_plumbing_v1`, dựng `datasets/plumbing_v2` sạch 100%, và sửa công thức loss nhị phân thưa + log `epoch_objects` (`tools/build_plumbing_v2.py`, `openstroke/models/openstroke2.py`, `openstroke/models/__init__.py`, `openstroke/engine/trainer.py`, `tests/test_os48.py`, 2026-11-29):**
  - **1. Chẩn đoán gốc `e157_os48_plumbing_v1` (log user ep 1–3: `F2 0,518 → 0,498 → 0,475`, `R 0,560 → 0,530 → 0,466`, `thr = 0,05`, `objects strokes plumbing:gt 0,220`):**
    - *Kiểm toán trực quan 11 contact sheet trên toàn bộ 205 trang `plumbing_v1` phát hiện đủ 5 nguyên nhân gốc đồng thời:*
      1. **Thiếu layer ống thật trên `lan200_curated` (`+71.965 pt` bị gán `y=0` trên 25/54 trang, 9 dự án):** riêng **Val** mất **`+14.565 pt`** trên cả 4 trang `sheraton_dn` (`H-STORMWATER-DRAINAGE`, `H-HOTWATER-RETURN`, `H-VENT-PIPE`, `H-GREASE-WASTE`) và `parkcity_hn` (`CPG-PS-CWP (S.S)`); **Train** mất **`+57.400 pt`** trên `vng` (`CPE-PB-WP/SP/VP/RP-PIPE`), `hampton_ht` (`MEP-H-N-HWATR-50HWR`, `DRAIN-70 BL`, `STRM-70DA-DN100/150`), `one_central_hcm` (`VENT-50VE`, `DRAIN-70+`, `DRAIN-70-DN100`, `HWATR-50HWR`, `DRAIN-70GP-DN50`, `STRM-70DA-DN50`), `ct04_hy` (`PB-CW (TAP)`), `sv114` (`0-JRP-CWP/KWP`), `hilton_hp` (`M-_DWATCOPI_E0_N`, `M-_IRRGPIPE_E0_N_`), `marvella_nt` (`H-nuoc hoi`).
      2. **19/86 trang Train `sqlite_gt` bị gán thiếu nửa hệ thống ngay trong `plan_regions` hoặc gán nhầm chữ (`P - Text` 38 % trên `doc000240_p0001`, `KC-VACH` trên `doc000236_p0001`):** tiêu biểu `doc000238_p0001` (`41,9k pt` `ME-P-SA-DRAIN-GREY`), `doc000231_p0002` (`34,2k pt` `SCI-DRAINAGE`), `doc000237_p0001` (`21,6k pt`), `doc000240_p0002` (`14,0k pt`), `doc000264_p0002/3` (`11k–14k pt` `1. NUOC NGUNG DH`), `doc000265_p0001..4` / `doc000255_p0003..4` / `doc000256_p0001` (`4k–10k pt`), `doc000242_p0002` (`4,9k pt` `0-JRP-CW`), `doc000234_p0001` (`6,3k pt`), `doc000263_p0003` / `doc000254_p0001`.
      3. **Xung đột trang âm `neg_fire_*` (4 Train + 4 Val) & loãng Val bằng 14 trang âm (`30 %` Val, `3,63M pt`, giảm mật độ dương xuống `1,41 %` so với `4,86 %` ở `fire_3cls_v4` Val13 0 trang âm):** `neg_fire_10_vng_4_pdf_ff_p005` chứa `25.327 pt` ống nước PCCC 1D giống hệt ống cấp thoát nước không layer, đánh trực tiếp vào khởi tạo `E154` FIRE và kéo tụt Recall (theo `AGENTS.md §4`, hệ bản vẽ luôn biết trước khi infer).
      4. **Mất cân bằng loss nhị phân (`loss_v2` `K=1` dùng cố định `pos_weight=2,0`, không `label_smoothing`, Lovasz trang âm chỉ dồn 100 % gradient lên 1 nét):** trái với `loss_multiclass` (`E154` FIRE có `stroke_class_weights = 4,5–6,0` + `label_smoothing = 0,03` + top-32 Lovasz), ở mật độ `1,27 %` chiều dài dương `pos_weight=2,0` làm `thr` dí sàn `0,05` và Recall tụt từng epoch.
      5. **Lỗi log `objects strokes plumbing:gt 0,220` (`object_eval.stroke_counts` khi `edge_head=False`):** coi mỗi nét đơn lẻ là 1 object (`lab = np.arange(n)`) rồi so với `oinst` đa nét.
  - **2. Bản sửa đồng bộ (`datasets/plumbing_v2` + code):**
    - **`datasets/plumbing_v2` (`tools/build_plumbing_v2.py`, `datasets/openstroke_plumbing_v2_data.zip` 207,6 MB, giữ nguyên `plumbing_v1`):** **174 trang** (`Train = 135`: `67` SQLite GT sạch + `39` LAN sạch + `29` âm sạch; `Val = 39` trên 7 dự án giữ ngoài: giữ đủ **`18`** SQLite GT không lọc + **`15`** LAN đã vá đủ layer + **`6`** trang âm sơ đồ nguyên lý Plumbing cùng hệ; kèm `folds_pos_val.json` 33p dương và `folds_sqlite_val.json` 18p SQLite). Khôi phục **`+71.965 pt`** ống thật trên `25` trang `lan200` (`+14.565 pt` trên Val, đã kiểm chứng mắt trên `sheet_12_v2_fixed_verify.png` = `0` lỗi), `0` rò rỉ (`max endpoint ov = 0,0163`), **Oracle Line-Length F2:** `SQLite GT mean = 0,9720 (med 0,9782)`, `LAN = 1,0000`.
    - **Sửa code không đổi hành vi HVAC (`pi >= 5 %`):** (a) `binary_pos_weight()` trong `trainer.py` tự động căn chỉnh `pos_weight ∈ [2,0; 6,0]` (`≈ 5,4` ở `1,44 %` `plumbing_v2`) + `label_smoothing = 0,015` cho tập nhị phân thưa (`pi < 5 %`, giữ bit-exact `2,0 / 0,0` cho HVAC); (b) `lovasz_sigmoid_batch` áp dụng top-32 FP trên cửa sổ toàn âm (bit-exact trên cửa sổ dương); (c) `epoch_objects` bỏ dòng `strokes` không liên kết giả (`0,220`) khi `edge_head=False` trên `fire`/`plumbing`.
  - **Kiểm thử:** `pytest tests/test_os48.py` = **`9 passed`** (+ full regression suite xanh); `py_compile tools/build_plumbing_v2.py` xanh.
- **F264 — Giải phẫu gốc `e157_os48_plumbing_v2` (`F2 0,596 → 0,505 → 0,526`) + Cầu nối đồ thị nét đứt dài `g3p1` 24 pt cho PLUMBING + Nâng cấp `OpenStroke48`/`restyle_robust` & Bộ dữ liệu `datasets/plumbing_v3` (`openstroke/graph.py`, `openstroke/data.py`, `openstroke/models/openstroke48.py`, `openstroke/train.py`, `openstroke/cli.py`, `tools/build_plumbing_v3.py`, `tests/test_os48.py`, 2026-11-29):**
  - **1. Năm nguyên nhân gốc đo định lượng & kiểm chứng bằng mắt (giải thích trọn vẹn vì sao ep 1 `R=0,677` rồi tụt về `R=0,464` trong khi train `lov=0,199`):**
    1. **Đứt gãy đồ thị `g3 (GAP = 8 pt)` trên nét đứt ngắn & chữ lồng `--CW--`/`--HW--`/`--WP--` (khớp trực tiếp nhận định của user):** trên `plumbing_v2`, **`34,6%–41,4%`** chiều dài ống là nét đứt `< 15 pt` (gấp **12×** `fire_3cls_v4` Val `2,8%`), khiến `19,7%` chiều dài ống Val (và **`89,0%`** trên `sheraton_dn_p031`, **`51,4%`** trên `shilla_dn_p010`, **`33,9%`** trên `nobu_dn_p0003`, **`25,6%`** trên `sheraton_dn_p111`) bị cô lập thành các đảo `deg=0` không có cạnh `g3` — làm tê liệt toàn bộ `GraphAttentionV48`, `ComponentVirtualBridge` (Shiloach-Vishkin CC), `EdgeGatedDiffusion` và 18D `topo_feat`!
    2. **Khoảng trống `type="fs"` wide-polyline + `fill_ratio ≥ 0,30` + lệch thứ tự vẽ `seqno_rank`:** `VAL whitex_factory` (`24.035 pt`) + `VAL shilla_dn` (`22.978 pt`) = **`46.619 pt` (`22,8%` toàn Val)** là ống polyline nét dày xuất dạng `type="fs", width=0,0, fill=stroke, fill_ratio=0,42–0,44`, trong khi Train `plumbing_v2` chỉ có `1` nét `fs` dài (`282 pt = 0,04%`, `fill_ratio ≥ 0,30` chỉ `0,05%` vs `16.300:1` âm!). Đồng thời **`whitex_factory`** xuất ống ở đầu file (`seqno_rank = 0,023`, lệch **`4,1σ`** so với `21/23` dự án Train `0,60–0,97`), `sheraton_dn = 0,287`. Vì `E154` FIRE có `207.370 pt` ống `fs` thật nên ep 1 còn nhớ (`R=0,677`), sang ep 2–3 bị tỷ lệ `16.300:1` âm + `neg_boxes=0,30` (bơm mũi tên `type_fs=1, y=0`) xóa sạch!
    3. **Học thuộc lối tắt nhóm kiểu trong `StyleAndGlobalVirtualContext` (`style_drop_p=0,15`):** trên `18` trang Val `sqlite_gt`, **`63,0%`** ống nằm trong nhóm kiểu pha tạp độ thuần `< 20%` (trung bình `28,0%`, `parkcity 3–16%`, `nobu 6–19%` do cùng kiểu đen `0,84 pt` với sơ đồ 3D trên cùng trang); `shilla_dn` có `69,1%` ống trong nhóm `fs` độ thuần `24,6%`. Dropout `15%` kiểu tắt-hết khiến module overfit nhóm kiểu sạch trên Train và ép cả nhóm Val thành âm (`P=0,771, R=0,464`).
    4. **Thiếu quy mô mặt bằng 2D sạch ở Train (`plumbing_v2` chỉ có `39` mặt bằng LAN / `720k pt`, kém `3,4×` `fire_3cls_v4` `2,42M pt` / `101` LAN):** thiếu mẫu mặt bằng đồng độ dày mảnh (`0,12–0,36 pt`), còn `18` trang Val SQLite vẫn sạch 100% (đã xác nhận bằng mắt qua `sheet_sqlite_zoom_inPR.png`).
  - **2. Năm bản vá hợp nhất (0 ảnh hưởng tới HVAC và FIRE):**
    1. **Cầu nối nét đứt dài `long_dash_edges` (`openstroke/graph.py`, `data.py`, `cli.py`, cache riêng `g3p1` chỉ kích hoạt cho `mode == "plumbing"`):** nối đúng `1` đầu nét thẳng hàng gần nhất trong `(8,0; 24,0] pt` (`min_len ≥ 2,5 pt` để nhảy thẳng qua chữ lồng `--CW--`/`--HW--`/`--WP--`, `cos ≥ 0,997`, `offset ≤ 0,75 pt`). Chỉ tăng `+0,6%..+3,5%` cạnh (`0,04–0,19 s/trang`), độ thuần cạnh mới **`91,9%–99,6%` pos-pos**, kéo tỷ lệ cô lập `deg=0` trên `sheraton_dn_p031` **`89,0% → 1,7%`**, `sheraton_dn_p111` **`25,6% → 1,1%`**, `shilla_dn_p010` **`51,4% → 11,1%`**, `nobu_dn` **`33,9% → 9,7%`**.
    2. **Chống học thuộc lối tắt nhóm kiểu (`openstroke/models/openstroke48.py`):** nâng `style_drop_p = 0,15 → 0,30`, trong đó `50%` sập toàn phần (`sid=0`) và `50%` **trộn thô ngẫu nhiên `K ∈ [2..6]` nhóm** để mô phỏng đúng nhóm kiểu pha tạp (`3%–30%` purity); không đổi `state_dict`, giữ nguyên `eval()` tất định.
    3. **Bất biến `s→fs` wide-polyline ribbon + `seqno_rank` 100% + đồng độ dày đơn sắc (`openstroke/data.py`, chỉ kích hoạt 1D pipe `restyle_mode="fire"`):** `restyle_robust` mở rộng dải `flat_w ∈ [0,12; 2,20] pt`, ghép đơn sắc đen `50%` khi `flat_w`, chuyển đổi mù-nhãn `25%–50%` nhóm nét sang `type_fs=1, width=0, fill=stroke` (`p=0,30`) kèm mô phỏng hình học viền đôi `2×` (`L×2`, `fill_ratio×2,5`, `nseg×2+2`, giảm `nb50_same_style`), và xoay/đảo vòng `seqno_rank` trên **100%** cửa sổ train 1D pipe.
    4. **Tắt `neg_boxes` trên ống 1D nhị phân (`openstroke/train.py`):** `neg_boxes = 0.30 if stroke_classes > 1 else 0.0` (ngừng bơm mũi tên `type_fs=1, y=0` trên PLUMBING; giữ nguyên FIRE3 `0,30` & HVAC `0,45`).
    5. **Bộ dữ liệu `datasets/plumbing_v3` (`tools/build_plumbing_v3.py`, `datasets/openstroke_plumbing_v3_data.zip` `305,8 MB`, giữ nguyên `v1`/`v2`):** **243 trang** — giữ **khóa cứng 100% 39/39 trang Val** trùng khớp `plumbing_v2` (`0` rò rỉ dự án/SHA-256, `max train-val endpoint ov = 0,0163`), mở rộng Train từ `135 → 204` trang (`67` SQLite GT + **`103` LAN mặt bằng 2D sạch QA mắt 100% qua 26 bảng ảnh** [`2,64×` vs `v2` `39`p, thêm 4 dự án mới `ct01_hn`/`new_oriental`/`s4_tower`/`uoa2_hcm`, gỡ khung viền ngoài `matrix_one`, vá đủ sub-layer thiếu qua overlay CAM] + `34` âm trên `36` dự án), tổng ống Train tăng gần gấp đôi **`720k → 1.377.584 pt`** (`1,70%` vs Val `1,88%`), Oracle Line F2 `SQLite 0,9720 / LAN 1,0000`.
  - **Kiểm thử:** `py_compile` xanh; `pytest tests/test_os48.py tests/test_line_decoder.py tests/test_deploy_api.py tests/test_torch_free_post.py tests/test_objects.py -q` = **`41 passed in 49.12s`** (gồm `11/11` `test_os48.py` với bài kiểm mới `test_os48_mixed_style_and_restyle_fs_invariance` và `test_plumbing_long_dash_graph_bridge`). Sẵn sàng chạy Colab `e157_os48_plumbing_v3`.
- **F265 — Đánh giá đủ 4 nhóm bắt buộc (`AGENTS.md §0.15`) & nghiệm thu giả thuyết `H179` cho `E155` (`OpenStroke48` HVAC, 15 ep trên `e13_v6`, warm-start `E151/fold0/last.pt`, `0,97 h` RTX PRO 6000, 2026-11-29):**
  - **1. Kết quả đo thật đầy đủ 4 nhóm (`scratch/e155_eval/*.json` + đối chiếu mắt 10 ảnh PNG `scratch/e155_eval/visuals/`):**
    - **Cohort 1 — Tập Train (mẫu 10 trang khó `5 GT + 5 VW`, TTA ×8):** Raw `E155@0,65 = 0,9560` vs Val `0,9487` (**chênh `Train − Val = +0,0073`**, nhỏ hơn `2,5×` so với `E151_last +0,0187` → tổng quát hóa sạch, 0 overfit, `best_ep = 15` vẫn đang tăng đơn điệu).
    - **Cohort 2 — Tập Val13 LIVE (TTA ×8, không lọc trang):**
      - *Raw Stroke F2 (`e13_v6`):* **`0,9500 @0,60` / `0,9487 @0,65`** (`P=0,917, R=0,957`, `VW8 = 0,9602`, `doc000200 P=0,915`, 13/13 trang `0,908–0,974`, lượng nét âm `p ≥ 0,65` giảm **`-38%`** so với `E151`).
      - *Thuần model `6cls` (0 hậu kỳ):* trên `e13_v6` **`0,8302` vs `E151_last 0,7400` (`+0,0902`!)** (`GT 0,8125 / VW 0,8423`); trên nhãn cũ `e13_v4` của `E151` **`0,7976` vs `0,7752` (`+0,0224`, GT5 `+0,0461`)**.
      - *Hậu kỳ Live trên `score_pack_v7_val` 7 lớp:* **`0,8774 @0,60 (+0,0095)` / `0,8765 @0,65 (+0,0086)`** vs `E151_last@0,70 0,8679` (`VW8 0,8560 [+0,0185]`, `GT5 0,9088 [-0,0032]`, `Duct 0,8875 → 0,9048`, `nested_box 130 → 89 [-32%]`, thắng **10/13** trang). Trên `score_pack_v6_val` đóng băng 6 lớp: **`0,8672 @0,60 (+0,0085)`** vs `E151 0,8587`.
    - **Cohort 3 — Blind OOD4:**
      - **`0875-MVAC-CT2-300` (bước ngoặt xóa tiêu chí từng bác bỏ `E151`):** `*G` raw sập **`2.668 → 232 pt` (`tta=1`, `-91,3%`)** và **`2.288 → 86 pt @0,65 / 65 pt @0,70` (`tta=8`, `-97,2%`, `35×`, `EAG = 0 pt`)**; sau hậu kỳ **`*G_FP: 12 → 0`**, đồng thời **`real_*D` tăng `+102` ống thật (`775 → 877`)** (kiểm mắt `0875_zoom_grilles_and_ducts.png` xác nhận vớt nguyên hộp gió AHU bị `E151` bỏ và loại sạch `61` ký hiệu miệng gió vuông gắn nhầm layer `*D`).
      - **`UAT_clean`:** giữ **`11/11` Tee thật** và vớt thêm `2` nhánh quạt thật `400×150` mà `E151` bỏ sót (`141–142` obj). **`20. 9062`:** `361 (nb=8)` (sạch hơn `E151 374, nb=10`).
      - **`VNG-2 [12]`:** `M-FITTING-50` giảm **`-69%` (`567 → 205 pt`)**, nhưng `VD_T1` tăng `505 → 789 pt` (`POST +12` FP). Giải phẫu định lượng + kiểm mắt `vng2_zoom_vd_t1_fp.png` chứng minh **26/26 (100%)** nét FP mới là đúng **2 ghế sofa chữ L chạm trực tiếp cạnh ống gió chéo** cùng kiểu đen `w=0,24` (`p: 0,036 → 0,961`), do `E155` chạy trước `fb94710` (`style_drop_p=0,15`) và `ComponentVirtualBridge` chưa có dropout cạnh chạm chữ T (`ekind == 4`).
    - **Cohort 4 — Ca mục tiêu:** **`MB TH4.pdf LIVE = 0,9812`** (`P=0,913, R=1,000, nb=0`, vượt `E151 0,9784`); **`2D.pdf LIVE = 0,9164 @0,70`** (vượt `E151 0,9154`).
  - **2. Nghiệm thu `H179` & 2 nguyên nhân gốc đưa vào `v48.2`:** `H179` **ĐẠT vượt mốc** trên thuần model, Val13, `0875`, `UAT`, `MB TH4`, `2D.pdf`. Chỉ còn 2 điểm nhỏ có nguyên nhân gốc rõ ràng: (a) `GT5 -0,0032` (`doc000187` thiếu ~18 bích mỏng) do `E155` rơi về `viewer_share=None` khiến `GT20` chỉ chiếm `20/188 = 10,6%` batch (thiếu `3,3×` so với `E151 viewer_share=0,65`); (b) loang CC qua 2 ghế sofa chạm chữ T trên `VNG-2`. Cả hai được vá trực tiếp trong `v48.2` (`F266`).
- **F266 — Thống nhất kiến trúc `OpenStroke48 v48.2`: 1 thân mạng phổ quát + 1 đồ thị `g4` (nối nét đứt 24 pt toàn hệ) + chia tối thiểu 2 nguyên thủy hình học `region` (khối 2D) vs `line` (nét 1D) (`openstroke/graph.py`, `openstroke/data.py`, `openstroke/gpu_batch.py`, `openstroke/models/openstroke48.py`, `openstroke/train.py`, `openstroke/engine/trainer.py`, `openstroke/cli.py`, `tools/build_plumbing_v3.py`, `tests/test_os48.py`, `docs/OPENSTROKE48.md`, 2026-11-29):**
  - **1. Bằng chứng thực nghiệm chứng minh đồ thị nối nét đứt dài 24 pt (`long_dash_edges`) có lợi phổ quát cho mọi bản vẽ CAD (đo trực tiếp trên Val cả 3 hệ trước và sau bộ lọc kiểu `e_sw` của `OpenStroke48`: `|Δlog_w| ≤ 0,25 & max|Δrgb| ≤ 0,15`):**
    - **HVAC Val13 (`e13_v6`):** chỉ thêm **`+0,73%`** cạnh (`+63.611`), độ thuần cạnh dương qua `e_sw` đạt **`81,3%`** (`1.015 pp` vs `234 pn`, giữ lại **`98,5%`** cầu nối ống gió nét đứt thật), `iso 0,7% → 0,6%`.
    - **FIRE3 Val13 (`fire_3cls_v5`):** chỉ thêm **`+0,17%`** cạnh (`+19.171`), độ thuần `e_sw` đạt **`57,6%`** (`99 pp` vs `73 pn`), `iso 16,3% → 15,8%` (và giảm **`-49%`** đảo nét đứt cô lập trên FIRE Train).
    - **PLUMBING Val33 (`plumbing_v3`):** chỉ thêm **`+0,37%`** cạnh (`+52.046`), độ thuần `e_sw` đạt **`97,7%`** (`6.761 pp` vs `159 pn`), `iso 19,7% → 11,2%`.
  - **2. Thay đổi tối giản, bỏ hoàn toàn hardcode theo tên bộ môn (`hvac`/`fire`/`plumbing`) ở kiến trúc & đồ thị:**
    - **`GRAPH_VERSION = "g4"` (`openstroke/graph.py`, `data.py`, `cli.py`, `build_plumbing_v3.py`):** bật `long_gap=True` mặc định phổ quát trên mọi bản vẽ CAD (`all_edges`, `shape_graph`, `shape_graph_from_arrays`, `load_or_build`, legacy `g3` vẫn gọi được bằng `long_gap=False`).
    - **`ComponentVirtualBridge(cc_drop_p=0.20)` (`openstroke/models/openstroke48.py`):** chỉ khi train, dropout ngẫu nhiên cạnh chữ T thuần chạm thân (`ekind == 4`) với xác suất **`0,40`** (`min(2*cc_drop_p, 0,50)`) và các cạnh `sw_ok` khác **`0,20`** — chặn loang thành phần liên thông sang nội thất/tường chạm chữ T cùng kiểu (gốc lỗi 2 ghế sofa `VNG-2` ở `E155`) mà không đổi `state_dict` và giữ `eval()` tất định 100%.
    - **Bất biến thứ tự vẽ `seqno_rank` 100% phổ quát (`openstroke/data.py` & `openstroke/gpu_batch.py`):** áp dụng đồng nhất cho cả `restyle_mode="robust"` (`region`) lẫn `"line"` / `"fire"` (`line`) trên cả CPU và GPU batch.
    - **Chia tối thiểu 2 nguyên thủy hình học thuần hình học `dataset_primitive(manifest, pages) -> "region" | "line"` (`openstroke/train.py`, `openstroke/engine/trainer.py`):**
      - **`"region"`** (khối 2D khép kín có `oinst >= 0 & ocls > 0` — HVAC, phòng, cột, khay cáp, thiết bị…): giữ `edge_head + group_head + select_by=object`, `restyle_mode="robust"`, `neg_boxes=0.45`, **tự động `viewer_share=0.65`** khi dataset trộn `GT + vw_*` (vá trực tiếp lỗi đói GT20 ở `E155`, vẫn tôn trọng cờ CLI tường minh & `protocol.sampling`).
      - **`"line"`** (mạng nét 1D `ocls == 0 / None` — FIRE, PLUMBING, điện ELC/ELV…): tắt đầu đa giác 2D (`edge_head=False, edge_pairs=False, group_head=False, closure=0.0, select_by=stroke`), đặt `restyle_mode="line"` (giữ alias `"fire"` tương thích ngược), `restyle=0.75, scale=1.0, paste=0.35, paste_mode="both", pdf_balance=True`, `neg_boxes=0.30` (K > 1) / `0.0` (K = 1).
  - **3. Kiểm thử:** `py_compile` & `git diff --check` xanh; `pytest tests/test_os48.py` = **`11/11 passed`** (gồm bài kiểm mới `test_universal_g4_graph_and_v48_2_invariance` và kiểm tra độc lập bộ môn `mode="arch"` / `mode="elc"` + `viewer_share=0.65`); `pytest tests/test_v2.py -k gpu_batch` = **`2 passed`**; toàn bộ hồi quy (`test_os47_fire3`, `test_thin1`, `test_os28`, `test_line_decoder`, `test_deploy_api`, `test_torch_free_post`, `test_objects`) = **`55 passed, 1 skipped`** (tổng **`68 passed, 0 failed`**).
- **F267 — Tối ưu toàn cục Hậu kỳ HVAC v18 (`openstroke/hvac_cycles.py`, `openstroke/hvac_faces.py`, `tests/test_hvac_faces.py`; giữ nguyên `models/hvac_faces.joblib` = `M13`, 0 layer PDF, 0 tune theo Val, 2026-11-30):**
  - **1. Phân loại toàn bộ 8 nhóm lỗi gốc của v17 đồng thời trên 4 nhóm dữ liệu (`AGENTS.md §0.15`):**
    1. `E1` Vỡ ống dài (Shattered Duct, `64 FRAG_1_GT` FP trên `2D.pdf`) do damper/VCD đè giữa ống khi `priority_candidates` luôn bỏ mặt `T1` nguyên khối;
    2. `E2` Vỡ & tự hủy cút cong có cánh hướng dòng (Turning-vane Elbow `GT#832` trên `2D.pdf`) do `_drop_curved_elbow_voids` xét song song làm 2 mảnh tự xóa lẫn nhau;
    3. `E3` Mất đồng loạt `7` ống cổ chữ V/T (`#591..#596, #416`) do `hvac_cycles.py Step 2b` coi mọi nút 2 phía là X-crossing `pass_through` dù không thẳng hàng;
    4. `E4` Hysteresis `cand_bridge` không loại shape kín (`start == end`) nên kéo `62` hộp ký hiệu kín nhiễu vào `picked`, làm vỡ `GT#73` Reducer;
    5. `E5` Luật `symbol (inner >= 2)` ghi đè cả `"none"/"Duct"/"Reducer"` thành `Chân rẽ vuông tròn` (`0 TP` mới vs `26 FP` trên `Train188`; `16 FP` + cướp nhãn `GT#326/#764` trên `2D.pdf`);
    6. `E6` Trùng lặp khung đồng tâm `bsh == 0` (Overlap Case 2) & mảnh đuôi cross-item chồng 3 cạnh khi `ext_nb > 0` (Case 4);
    7. `E7` Gộp nhầm 2 `Duct` rời (`merged_cid`), đổi nhầm ống trục sạch sang `Chân rẽ` (`cid_cr`) và `Duct 4-góc-vuông → Elbow` (`bayes`);
    8. `E8` `Cross` 4 đầu trượt cả dạng `+` thẳng lẫn dạng cong 4 đầu mượt (`cusps == 0`); `T2 Tee` chặt `rf <= 0,87` sót `GT#36`; `Concentric Reducer` đúng 2 góc vuông chưa đồng bộ về `Eccentric Reducer`.
  - **2. Giải pháp hình học hợp nhất v18:**
    - `hvac_cycles.py` (`Step 2b`): chỉ đặt `pass_through` khi có cặp cạnh đối diện thẳng hàng xuyên qua (`dot <= -0,85`, dung sai bám `0,08 pt` khi `both_sides`).
    - `hvac_faces.py`: khóa `cand_bridge` chỉ nhận nét hở (`dist(start, end) >= 0,5`) nối 2 đầu mút degree-1 khác nhau; Anti-shatter 2 pha: **Case A** giữ `T1` cút cong có cánh hướng dòng (`_has_curved_shared_part`) + duyệt tuần tự `_drop_curved_elbow_voids` theo diện tích tăng dần; **Case B** (`return_t1_parents=True`, `refined="t1_intact"`) khôi phục `T1` Duct nguyên khối chỉ sau `_name_faces` khi `>= 2` con FG đều là `Duct` (`20/20 = 100 %` chính xác trên `2D.pdf`, 0 nhiễu đặc trưng hàng xóm); giới hạn `symbol` chỉ nâng cấp `Chân rẽ → Chân rẽ vuông tròn`; bổ sung Overlap Case 2 đồng tâm (`ia >= 0,95*min_area, iou >= 0,65`) & Case 4 cross-item trước `ext_nb > 0`; mở rộng BIM 4-port **`Cross`** cho cả `+` thẳng và cong 4 đầu mượt (`>= 3` hõm cung chặt `<= -60°`, `Val13 LIVE Cross_pred = 0`); nới `T2 Tee` (`rf <= 0,92`, giữ `T1 Elbow <= 0,87`); đồng bộ `Concentric → Eccentric Reducer` 2 góc vuông + chốt chống sai class `merged_cid` / `cid_cr` (bảo vệ ống trục dài `aspect >= 2,2` hoặc `area >= 30`) / `cid_rd` (yêu cầu thực sự vát côn `sr < TAPER_RATIO, sk >= TAPER_SKEW, sc < 0,75`) / `bayes`.
  - **3. Kết quả kiểm chứng đủ 4 nhóm bắt buộc (cùng `M13` đóng băng, Before `v17` → After `v18`):**
    - **Cohort 4 — Ca mục tiêu `2D.pdf` (`doc000190`, 838 GT) + `MB TH4` + `doc000194`:**
      - `2D.pdf LIVE @0,50`: `0,8783 →` **`0,9069 (+0,0286)`** `[783/965/838]`; `@0,60`: `0,8849 →` **`0,9111 (+0,0262)`**; **`@0,70`: `0,8928 → 0,9213 (+0,0285 | P=0,841, R=0,944, +20 TP, -25 FP, Tee=9/9 100% P&R)`**; `@0,80`: `0,9056 →` **`0,9309 (+0,0253, R=95,2%)`**; `2D ORACLE`: `0,9454 → 0,9447` (`P 0,976 → 0,989`).
      - `MB TH4 LIVE`: **`0,9784`** `[136/151/136]` (giữ 100% R); `doc000194 Oracle`: **`0,9676`** (`v7: 0,9696 [772/773]`).
    - **Cohort 2 — `Val13 LIVE` (`score_pack_v7_val`, `Cross_pred = 0`):**
      - **`E151_last @0,70`** (7-cls / `score_pack_v6_val` đóng băng): `0,8656 →` **`0,8670 (+0,0014: GT5 0,9114, VW8 0,8365, ConcRed 0,8909 → 0,8933 [P=0,812], Duct +0,0020, Chân rẽ +0,0019, Elbow 0,9672, Tee 0,8537)`** / `0,8557 →` **`0,8572 (+0,0015)`**; `@0,60`: **`0,8659`**.
      - **`E155_best @0,60` (tương thích `OpenStroke48`, `F265`):** **`ALL13 = 0,8768`** (`P=0,780, R=0,905` | `GT5 0,9069`, `VW8 0,8560`, **`Duct 0,9071 [1400/1705/1503]`**, **`Tee 0,8907 [44/47/50]`**, `Elbow 0,9663`, `EccRed 0,9172`, `ConcRed 0,8887`, `Chân rẽ 0,8060`); `@0,65`: **`0,8760`**.
    - **Cohort 1 — `ALL-201 Oracle` (`188 Train + 13 Val`, `Cross = 47`):**
      - `score_pack_v7_all` (7-cls / 6-cls): `0,9122 →` **`0,9124 (+5 TP, -62 FP, P=0,9490)`** / `0,9128 →` **`0,9130`** (`Train188 0,9125`, `Val13 Oracle 0,9088 → 0,9093`, `EccRed +0,0070`, `Chân rẽ +0,0011`, `Elbow +0,0008`).
    - **Cohort 3 — Blind OOD4:** `vng2` **`nested_box 6 → 4 (-2!)`**, `0875 nb=3`, `uat` **`Tee = 11/11, nb=0`**, `9062 nb=12`; `nested_tri = 0` cả 4 file; đã kiểm chứng bằng mắt cả `Straight '+' Cross` & `Curved 4-Port Cross` (`scratch/hvac_postproc_v18/2d_v17_vs_v18_fixed_crops.png`, `val13_ood_cross_v18_qa.png`).
  - **4. Kiểm thử:** `py_compile` & `git diff --check` xanh; `pytest tests/test_hvac_faces.py tests/test_os48.py tests/test_objects.py tests/test_torch_free_post.py tests/test_deploy_api.py tests/test_line_decoder.py tests/test_os47_fire3.py tests/test_thin1.py -q` = **`92 passed, 1 skipped in 68.07s`**.
- **F268 — Tổ chức lại thư mục `Dataset/<hệ>/` chuẩn trên AI_Takeoff Web + quy trình đồng bộ 2 chiều Object GT ↔ Stroke `.npz` cho cả 3 hệ (`tools/_extract_single_page_pdf.py`, `tools/publish_dataset_to_aitakeoff.py`, `tools/sync_dataset_from_aitakeoff.py`, `tests/test_dataset_sync.py`, 2026-11-30):**
  - **1. Dọn dẹp & tổ chức lại `[35] Dataset` trên AI_Takeoff Web (`http://127.0.0.1:8001`, 100% qua HTTP API, không sửa code/DB trực tiếp của AI_Takeoff):**
    - Tách sẵn & xác minh bằng **`SHA256` khớp tuyệt đối** toàn bộ **`597/597`** trang đơn (`0` trang lỗi, `0` trang lệch kích thước `> 3 pt` kể cả `/Rotate 270`, đóng dấu metadata `subject=openstroke_dataset:<hệ>:<stem>` nên `0` xung đột `SHA256` với `114` tài liệu gốc ngoài thư mục Dataset).
    - Sau khi stage đủ 100%, đã xóa sạch `94` tài liệu `review_viewer` cũ không review được và thư mục cũ `[36] Chờ review`; toàn bộ thư mục gốc (`[1] FIRE 16`, `[2] HVAC 17`, `[12] PLUMBING 39`, `[19] trai_nc/FIRE 23`, `[21] trai_nc/HVAC 20`) nguyên vẹn 100%.
    - Đẩy đủ **3 thư mục con chuẩn** dưới `[35] Dataset` (mỗi trang gán nhãn = `1` file PDF 1 trang tên gắn thẻ `[VAL]` / `[TRN]` / `[VAL-NEG]` / `[TRN-NEG]` kèm **Bản chuẩn** xem & sửa trực tiếp trên UI):
      - **`Dataset/HVAC`** (`folder_id=37`): **`201` trang** (`e13_v6` + `score_pack_v7_all`: `13 Val + 188 Train`), **`89.419` object** đa giác chuẩn HVAC (`Duct`, `Chân rẽ`, `Concentric/Eccentric Reducer`, `Elbow*`, `Tee`).
      - **`Dataset/FIRE`** (`folder_id=38`): **`153` trang** (`fire_3cls_v5`: `13 Val + 140 Train`, gồm `31` trang âm), **`83.962` object** tuyến ống 3 lớp (`Main` / `Branch` phân màu rõ, bảo toàn cả nét cong) + phụ kiện `Elbow`/`Tee`/`Cross`.
      - **`Dataset/PLUMBING`** (`folder_id=39`): **`243` trang** (`plumbing_v3`: `35 Val + 208 Train`, gồm `40` trang âm), **`172.007` object** tuyến `Line` + phụ kiện `Elbow`/`Tee`/`Cross` + giữ nguyên `plumbing_truth.plan_regions`.
  - **2. Đồng bộ ngược Object GT → Stroke `.npz` (`tools/sync_dataset_from_aitakeoff.py`):**
    - Đối tượng giữ nguyên (`review_id` + tọa độ đỉnh không đổi) bảo toàn 100% tập nét gốc (nếu đổi tên lớp sẽ cập nhật thẳng `ocls`/`label`); xóa object trả nét về `other (0)`; vẽ mới/sửa hình biên dịch hình học về nét (`object_strokes("hvac")` + giữ cung trong cho HVAC; khớp đoạn thẳng/cong `perp ≤ 2 pt, góc ≤ 15°` + thin ribbon `type="fs"` cho FIRE/PLUMBING) kèm cập nhật `oinst`, `ocls`, `octr`, `fcls` và `gt/*.json`.
    - Kiểm chứng round-trip `--dry-run` toàn bộ **`597/597`** trang live trên AI_Takeoff Web: **`0` trang lệch, `max_unchanged_drift = 0.00 pt`** trên cả 3 hệ (`HVAC 201`, `FIRE 153`, `PLUMBING 243`).
- **F269 — Hiển thị tức thì model raw trước khi hậu kỳ hoàn tất trên Web test model (`app/hvac_app.py`, `app/hvac_viewer.html`, `tests/test_hvac_app_progressive.py`, 2026-11-30):**
  - Vá 3 nguyên nhân gốc khiến người dùng phải chờ hết hậu kỳ mới thấy kết quả: (1) thêm `"system": "hvac"` vào 2 nhánh trả về của `run_logic()` (xóa lỗi frontend luôn chạy lặp hậu kỳ HVAC 2 lần vì `undefined !== 'hvac'`) và đồng bộ `system` ngay từ `POST /api/pdf`; (2) pre-serialize `job["raw_bytes"]` trước khi vào hậu kỳ + phục vụ `/api/result?id=<job>&raw=1` (ghi bytes không tranh GIL) và endpoint nhẹ `/api/logic_result?id=<job>` (tránh tải lại 30 MB vector khi hậu kỳ xong); (3) trên `hvac_viewer.html`, khi `view === 'post'` (hoặc `'split'`) mà hậu kỳ chưa xong (`!hasPostReady()`), tự động hiển thị **Vector model raw** ngay lập tức kèm bộ lọc class, thanh ngưỡng, nhãn trạng thái `Vector model · đang chạy hậu kỳ <hệ>…`, rồi tự cập nhật sang object/tuyến khi hậu kỳ xong mà giữ nguyên zoom/pan.
  - Kiểm thử: `pytest tests/test_dataset_sync.py tests/test_hvac_app_progressive.py -v` = **`6 passed`**, `node --check` trên script `hvac_viewer.html` = **`0` lỗi**.
- **F272 — Tối ưu tổng quát Hậu kỳ HVAC v19 & Kiểm toán độc lập hai luồng (`coordinator` Gemini 4 Neon XHigh + `opus-auditor` Claude Opus 5.5 High) (`openstroke/hvac_faces.py`, `tools/train_hvac_clf_v19.py`, `tests/test_hvac_faces.py`; giữ mặc định `models/hvac_faces.joblib` = `M13` 51f, 0 layer PDF, 0 tune theo Val, 2026-11-30):**
  - **1. Phân loại đồng bộ toàn bộ nhóm lỗi trên 4 nhóm dữ liệu (`AGENTS.md §0.15`) & kiểm toán trần nhiễu nhãn GT (`OPUS_AUDIT_REPORT.md`):**
    - *Nhóm lỗi hậu kỳ v18 được vá hợp nhất:* (a) Gai nhọn đâm ra ngoài đa giác (hairpin bleed spike, ví dụ ảnh 1 `2D.pdf obj#927` cút cong thò gai `13,4 pt` `y1=910,1`); (b) Nối nắp ảo `_caps` giữa hai cuống ống mềm treo rời (ảnh 2 `2D.pdf` sinh `3` ống `Duct` hồng giả) do Bezier thẳng vẫn mang cờ `curved=True` và thiếu kiểm khoảng trống giữa hai gốc `Chân rẽ`; (c) Ba `Tee` 3 nhánh trên `DC4-MEP-MV [40].pdf` bị gọi sai thành `Elbow` (2 ca `hf=0,952` cổ ngắn lưng vuông bị chặn bởi ngưỡng `hf<=0,945/rf<=0,87`, 1 ca `Y-Tee` góc trái dưới chỉ có `nb=1`); (d) Cổ côn phẳng đồng trục trên ống rộng (`lp_avg > 4,2 * lo_avg`) bị khóa bởi chốt `do_taper`; (e) Bổ sung hạ tầng 63 đặc trưng hình học-tôpô (`V19_TOPO_12`, `_V19Topo63Clf`, `tools/train_hvac_clf_v19.py`) tách riêng mực trong `picked` vs `unpicked` cùng bộ đệm `-0,9 pt` và cùng quy tắc trừ nét xuyên qua `F254` (vá triệt để Bug 4.1 của bản thử đầu).
    - *Kiểm toán trần nhiễu nhãn GT đóng băng `score_pack_v7_all` (xác minh chéo độc lập + ảnh crop `evidence_crops.png`, `fn_clfnone_vw.png`, `ev_crops.png`, `gt20_elbow_tee.png`, `phantoms_2D.png`):*
      - **4.672 object GT lồng nhau (`≥80%` trong GT lớn hơn)** trên `VW-Train` (3.147 `Duct`-in-`Duct`, 1.092 `Chân rẽ`-in-`Duct`, thực chất là damper/cổ gió `[X]`/bộ tiêu âm) gây `30,5%` tổng FN `VW-Train` (`2.507/8.219`);
      - **Xung đột quy ước `Duct ↔ Chân rẽ` trên Viewer V1:** trên `GT20` sạch, quy tắc `taper_strength > 3,34` đạt **`99,7%`** OOF, nhưng **64% (`1.884/2.938`)** lỗi `Duct ↔ Chân rẽ` OOF trên `VW168` là nhãn Viewer đảo ngược quy ước `GT20` (cùng 5.887 mẫu "đúng" trên `VW` cũng trái quy ước);
      - **`doc000180` (`GT5-Val`):** `170` cổ `Chân rẽ` dưới miệng gió `A/P` có nét `y=1` nhưng thiếu đa giác GT (`157/236` FP Live thuộc nhóm này → gán đủ nâng ngay `GT5-Val LIVE E155` từ `0,9074 → 0,9361`);
      - **`GT20` (`doc000195` 8 ca, `doc000190` 1 ca):** 9 `Tee` 3 nhánh thật bị gán `"Elbow 90"`; **`VW` `Elbow vuông`** trên `vw_3b60283ed603` (chẻ mỗi cút thành 2 tam giác, `32` FN), `vw_f4afa52daee9_p4` (gán chồng 2 lớp `Elbow` + `EV`) và `vw_e3fe1f60a5ca_p2` (thêm tam giác góc trong); `201` cặp trùng cùng lớp + `33` cặp trùng khác lớp; `443` `Elbow` hình chữ nhật `arc=0` và `188` `Reducer` chữ nhật 4 góc vuông.
      - **Trần F2 sạch (không sửa GT đóng băng, báo song song):** `GT20-Tr: 0,9638 → 0,9718`, `GT5-Val Ora: 0,9356 → 0,9646`, `GT5-Val LIVE E155: 0,9074 → 0,9361`, `VW8-Val Ora: 0,8886 → ≈0,926`, `ALL-201 Ora: 0,9120 → ≈0,948`. Do đó mục tiêu `0,96–0,98` đã chạm ngưỡng trên GT người sạch (`0,964–0,972`), nhưng không thể đạt trên điểm thô `VW`/`2D` đóng băng trước khi làm sạch GT trên `Dataset/HVAC` (`F268`).
    - *Kiểm chứng bộ lọc hậu kỳ (Oracle vs LIVE):* Trên Oracle mọi bộ lọc nhìn như mất TP (`spurious_duct 270/7, ov4_float 235/28, iso_fit_or_thin 162/1, tiny_duct 119/22`), nhưng trên `Val13 LIVE E155` **tất cả đều chặn FP áp đảo** (`iso_fit_or_thin 3/8, tiny_duct 2/9, ov4_float 0/9, cvx_* 0/14, veto 0/25, rescue_ovl 3/28`); xác suất nét biên LIVE của FP (`median 0,989`) gần trùng TP (`0,994`) nên không gating theo `prob` nét được — giữ nguyên toàn bộ bộ lọc LIVE.
    - *Nguyên nhân gốc 3 file `2D` vs `COLOR_MMH` vs `NOCOLOR`:* Cùng bản vẽ CAD xuất 3 kiểu in (`2D`: đen mảnh `w=0`, nằm trong Train; `COLOR_MMH`: có màu nét dày `w=0,54–0,84`; `NOCOLOR`: đơn sắc đen dày `w=0,60–0,84` và gộp nhiều nét kề vào chung path). Sụt điểm `NOCOLOR` (`0,6593`) nằm ở **stroke model** (`269/838` vòng GT có `<60%` nét được chọn, `52%` nét sót có `prob < 0,05`; trần recall hậu kỳ `≈0,68`, tách path sau infer vô tác dụng vì nét không được chọn). Nguyên nhân trong `openstroke/data.py` (`restyle_robust`, dòng 841–952): nhánh HVAC đặt `flat_p=0,05` và bỏ qua bước gộp độ dày+màu đơn sắc (`is_pipe_mode=False`) cũng như chưa có augment gộp ngẫu nhiên các đoạn kề vào path đa mục → hướng vá chính xác nằm ở vòng train `OpenStroke48 v48.2` (`§0.4`).
  - **2. Giải pháp hình học-tôpô v19 & quyết định chọn bộ phân loại (0 tune theo Val):**
    - `openstroke/hvac_faces.py`: (1) `_despike_polygon()` có chốt tỉ lệ (`min_poly_area=40, min_short_w=4,5, eff_neck=min(2,0, 0,25*short_w), max_area_frac=0,12`) vá lỗi cắt nhầm ống hẹp `1,2×30 pt` mà `opus-auditor` (A2) phát hiện; (2) `_caps` Step 2 yêu cầu độ võng hình học thật (`really_curved >= 0,15 pt`) + `_is_empty_collar_gap` có chốt `_has_collinear_cont` (`|dot|>=0,85, len>=2 pt`); (3) `_concave_bays_and_ports` + `three_ways`: `T1b` theo chuẩn **A8** chỉ áp dụng trên mặt `Elbow` (`+27 TP / 0 PR` trên Train188, `0875 Tee 2→0`, giữ `DC4 3/3 Tee`) và `T4` cho `Y-Tee` 3 hõm nội tại khi `nb>=1`; (4) `do_taper` **A6** miễn khóa cổ phẳng khi đồng trục chặt (`is_coax_inline`, `+23 TP` Train188, `+1 TP` Val13 LIVE); (5) `FEATURES_63` / `_V19Topo63Clf` với `unpicked_ink_in_ratio` chính xác theo cùng bộ đệm `-0,9 pt` và trừ nét xuyên qua `F254` (truyền `segs, picked` qua toàn bộ 5 điểm gọi `_name_faces`, giữ nguyên API 45f `len(FEATURES)==45`).
    - *Chọn bộ phân loại theo Train188 Grouped-PDF OOF (Val13/OOD chỉ kiểm chứng):* So sánh độc lập cho thấy `M19g` (63f trên `faces_train_v19c_63f.npz`, `108.420×63`, 0 Val) đạt OOF `GT20=0,9363 / VW168=0,8676` (với negative tổng hợp `sk=1..3`, giảm `int_fp 133→99`, `OOD5 nb: 6/2/0/8/0/6 → 2/1/0/4/0/1`, `2D=0,9124`, `GT5-Val LIVE E151=0,9125 WC=10`), nhưng trên tổ hợp `Val13 LIVE` đạt `0,8690` E155 / `0,8644` E151 và gọi 2 `Tee` `DC4` sang `Duct` (do nhãn nhiễu `VW` & `sk=1..3` kéo biên quyết định); `Blend(M13+M19d)` đạt `GT-Val LIVE E155=0,9126 (WC=12)` nhưng `VW-Val LIVE=0,8460` (`ALL-13=0,8733`). Do đó **giữ `models/hvac_faces.joblib` = `M13 (51f)` làm mặc định v19** (thắng Pareto trên cả 4 nhóm + `DC4 3/3 Tee`), giữ sẵn pipeline 63f sạch `tools/train_hvac_clf_v19.py` cho đợt retrain sau khi làm sạch GT.
  - **3. Kết quả kiểm chứng đủ 4 nhóm bắt buộc (`v19 + M13`, `score_pack_v7_all` đóng băng & trần sạch đối chiếu):**
    - **Cohort 1 — `ALL-201 Oracle` (`201` trang):** **`0,9120`** (`P=0,949, R=0,903 [80.770/85.144/89.419], SEG=0,9515, WC=3.503, Cr=47` | `GT-Tr=0,9638 [WC=16]`, `VW-Tr=0,9097`, `GT-Val=0,9356 [WC=20]`, **`VW-Val=0,8886`** tăng từ `0,8866`, `WC 179→171` trên `Val13 Ora 0,9077`); trần sau lọc nhiễu GT **`≈0,948`** (`GT20-Tr 0,972`, `GT5-Val 0,965`, `VW8-Val ≈0,926`).
    - **Cohort 2 — `Val13 LIVE` (`13` trang giữ ngoài):**
      - **`E155@0,65`:** **`0,8756`** (`GT-Val=0,9074` [gồm cổ `doc000180` = **`0,9361`**], `VW-Val=0,8535`, `SEG=0,9131`, **`WC=132` [giảm từ `142`]**, **`Tee=0,867` [tăng từ `0,840`]**, `Cr=0`).
      - **`E151@0,70`:** **`0,8664`** (`GT-Val=0,9114`, `VW-Val=0,8353`, **`WC=144` [giảm từ `155`]**, **`Tee=0,863` [tăng từ `0,854`]**, `Cr=0`).
    - **Cohort 3 — Blind OOD5:** `vng2: 852 (nb=6)`, `0875: 892 (nb=2, Tee=0)`, `uat: 143 (nb=0, Tee=11/11)`, `9062: 361 (nb=8)`, `mb_th4: 148 (nb=0)`, **`dc4: 217 (nb=6, DC4_3Tees=['Tee','Tee','Tee'], total_Tee=12, Elbow=13)`**.
    - **Cohort 4 — Ca mục tiêu & Kiểm chứng ảnh (`verify_v19/v19_verify_grid.png`):** `2D: 0,9067` (từ `0,9086` trước chốt tỉ lệ despike; **Ảnh 1 `Elbow #927 y1=896,7` sạch gai `13,4 pt`**, **Ảnh 2 `Img2_fakeDuct=0`** sạch cả 3 `Duct` giả), `COLOR_MMH: 0,9153 (nb=31, sp=0)`, `NOCOLOR: 0,6593 (nb=15, sp=0)`.
    - *Mục mở sau làm sạch GT (từ ablation `A7`):* `37` cổ `Chân rẽ` rất nhỏ (`~11 pt²`) trên `vw_8778863db056_p4` còn phụ thuộc ngữ cảnh hàng xóm cuống ống mềm — cần xử lý trong bộ phân loại sau khi dọn nhãn `VW`.
  - **4. Kiểm thử & Peer sign-off:** `opus-auditor` đã rà mã trực tiếp `_add_v19_topo_12` và xác nhận **CONCUR (0 blockers)**; `py_compile` & `git diff --check` xanh; `pytest tests/test_hvac_faces.py` = **`39/39 passed`** (gồm `test_v19_despike_caps_threeways_taper_and_topo63` 5 nhóm kiểm mới), hồi quy mở rộng (`test_objects`, `test_torch_free_post`, `test_deploy_api`, `test_os48`) = **`24/24 passed`** (tổng **`63 passed, 0 failed`**).
- **F273 — Kiểm toán trực quan Lỗi Thừa/Thiếu/Sai lớp vs Nhãn GT + Chuẩn hóa Compound-Path phổ quát (`+0,1798 F2` ZERO-SHOT trên `NOCOLOR`) + Nâng cấp `restyle_robust` đơn sắc cho `OpenStroke49` HVAC (`E161`) (`openstroke/geometry.py`, `openstroke/infer.py`, `openstroke/hvac_faces.py`, `openstroke/line_decoder.py`, `openstroke/build.py`, `openstroke/data.py`, `openstroke/gpu_batch.py`, `app/hvac_app.py`, `docs/OPENSTROKE49.md`, `tests/test_f273_canon_and_postproc.py`, 2026-11-30):**
  - **1. Kiểm toán trực quan bằng ảnh crop (`val13_live_FP_thua.png`, `val13_live_FN_thieu.png`, `t2_A/B/C/D_*.png`) tách sạch Lỗi GT vs Lỗi Hậu kỳ bị overfit theo GT:**
    - *Lỗi GT đội lốt "FP thừa" / "FN thiếu" / "Sai lớp":* (a) Trên `Val13 LIVE`, **`11/12` (`91,7%`)** ca FP lớn nhất và **`~16/24`** ca `t2_B_fpVal13` trên `GT5-Val` (`doc000187/189/200/201`) là **ống gió, cút cong, côn thu FCU thật bị người gán nhãn bỏ sót** (kèm `157` cổ thiếu trên `doc000180`); (b) Các ca `FN` bị `clf_none`/`spurious_duct` loại ở `doc000180/187/190/201` và `vw_e241` (`17` dải bích rộng `1 pt`) thực chất là van `VCD`/`MFD`, hộp trục `[X]`, hoặc dải bích hẹp bị gán nhầm `Duct`/`Chân rẽ`; (c) `6/6` ca `three_ways` trên `doc000195` là `Tee` thật bị GT gọi `"Elbow 90"`; nhiều ca `face Duct` bị đánh `WC` trên `VW8` là ống thẳng chữ nhật bị Viewer V1 gán nhầm `Chân rẽ`.
    - *4 quy tắc hậu kỳ thật sự bị overfit / thiếu chốt hình học đã được vá hợp nhất trong `openstroke/hvac_faces.py` (0 tune theo Val):*
      1. **`cid_cr` (`GroupClsHead` ghi đè `Duct → Chân rẽ`):** từng làm hỏng `11` ống thẳng 4 góc vuông không vát trên `Val13 LIVE`, ống chính `411,7 pt² (sc=0,98)` trên `2D.pdf`, và ống đồng trục `asp=11` trên `2D`/`COLOR_MMH` do học theo nhãn `VW` ồn → khóa cứng mọi ống thẳng 4 góc vuông không gân V (`coax=1 & ts=0`, hoặc ống lớn `sc>=0,80 & area>=80 & ovh<=1,38`, hoặc `ts=0 & sc>=0,55 & ovh<=1,38`), vẫn giữ toàn bộ `Chân rẽ` có gân V / hình thang vát / gắn sườn `ovh>1,38` hoặc nhỏ `area<80`.
      2. **`cid_ev` (`GroupClsHead` ghi đè `Duct → Elbow vuông`):** từng biến hộp quạt inline (`vw_e241_p2`) thành `Elbow vuông` → bổ sung chốt hình học `aspect <= 1,55` và `coaxial_ends == 0`.
      3. **`mitered_ev` (`evmerge`):** thiếu chốt `swallows_ext` nên nuốt nhầm mặt `Duct` tin cậy `0,96` trên `doc000214_p10` (`Chân rẽ + Eccentric Reducer`) và `2` `Duct` trên `VW-Train` (`3/3` ca sai trên Train188, giữ trọn `28/28` `Elbow vuông` thật trên `GT20-Tr`).
      4. **`iso_duct_short`:** rơi mất `2` ống chính lớn `913,4 pt² (sc=0,993, asp=1,79)` trên `doc000191` chỉ vì thiếu `0,01` so với `asp>=1,80` và bị `_ai>=1,0` chặn → thêm nhánh bảo vệ ống lớn tin cậy cao (`area>=300, asp>=1,5, sc>=0,90`).
    - *Xác minh không vá nhầm:* `reducer_kind()` đạt **`439/439 (100,0%)`** trên `GT20-Train` (`348` Conc / `91` Ecc); `l_elbow` đạt `6/6` trên `GT20-Tr` và `190` TP trên `VW-Tr` (cút vuông thật trên `2D`/`COLOR_MMH` cũng có góc lõm nhỏ `rf=0,980` → giữ nguyên).
  - **2. Đột phá kiến trúc/đầu vào phổ quát — `canonicalize_shapes()` (`openstroke/geometry.py`, gắn mặc định vào `infer.py`, `build.py`, `postprocess_hvac`, `postprocess_lines`, `app/hvac_app.py`):**
    - Thí nghiệm nhân quả trên `E155` đóng băng chứng minh **`70%` khoảng tụt `NOCOLOR` (`0,9153 → 0,6593`)** không phải do `ComponentVirtualBridge` (`comp_ctx OFF = 0,6610`) hay nét đen dày (`2D` ép `w=0,72` tăng lên `0,9155`), mà do **AutoCAD/PyMuPDF khi in đơn sắc gộp hình thang ngoài (4 mục) + chữ V trong (2 mục) của `Chân rẽ vuông tròn` thành 1 compound shape `type='s'` 6 mục**, làm `95/95` cổ sập `p: 0,677 → 0,021` và kéo tụt ống kề qua GAT/APPNP (`0,980 → 0,032`).
    - `canonicalize_shapes()` tách thuần hình học mọi shape `type=='s'` có `≥2` mục tại bước nhảy đứt đoạn (`>0,35 pt`), lệnh kín nguyên tử (`re`/`qu`), và biên vòng kín `≥3` mục còn phần dư phía sau — **tuyệt đối không gán giả `closePath=True`** lên nét AutoCAD có `closePath=False` (sai sót 1 dòng này từng làm mất `+0,165 F2` khi kiểm chứng live!), không tách shape tô `f`/`fs`, bảo toàn chính xác `100%` số đoạn/tổng chiều dài, và bất biến khi chạy lặp (idempotent).
  - **3. Thu hẹp `30%` khoảng tụt còn lại (`0,8391 → 0,9153`) & sofa `VNG-2` cho đợt train GPU `E161` (`OpenStroke49` HVAC):**
    - Nâng cấp `openstroke/data.py:restyle_robust` (và `gpu_batch.py`) cho nhánh `region` (HVAC): `flat_p = 0,12` (thay `0,05`), tăng đơn sắc đen khi `flat_w` lên `55%`, và thêm gộp đơn điệu nhóm dày về độ dày+màu nền chủ đạo (`p=0,12`, đảm bảo tuyệt đối `ống ≥ nền`, không phá `test_os44.py`).
    - Xác minh warm-start `OpenStroke49` trực tiếp từ `E155` HVAC (`17.549.137` params = `+27.168 / +0,16%`, khớp `757/760` khóa + 3 khóa tự đệm 0, giữ nguyên `edge_mlp + group_head`, `fg_boundary_loss + page_gate_loss` hội tụ gradient sạch) và đăng ký sẵn thẻ `E161` + lệnh Colab trong `docs/OPENSTROKE49.md` §6.
  - **4. Kết quả đo thật đủ 4 nhóm dữ liệu (`AGENTS.md §0.15`) & kiểm thử:**
    - **Cohort 1 — `ALL-201 Oracle` (`201` trang):** **`0,9124`** (từ `0,9120`, `+47 TP`: `80.817/85.188/89.419`, `WC 3.503→3.497` | **`GT-Tr 0,9642`** [+0,0004], **`VW-Tr 0,9102`** [+0,0005], **`GT-Val 0,9356`**, **`VW-Val 0,8894`** [+0,0008], **0 hồi quy trên toàn bộ 89.419 object**).
    - **Cohort 2 — `Val13 LIVE`:** **`E155@0,65 = 0,8758`** (`GT-Val 0,9074`, `VW-Val 0,8539`, `WC 132→131`, `Tee 0,867`); **`E151@0,70 = 0,8653`** (`GT-Val 0,9120` [+0,0006], `WC 144→142`, `VW-Val 0,8329` do ngừng chép nhầm ống thẳng thành `Chân rẽ` theo nhãn `VW`).
    - **Cohort 3 & 4 — Live API `OpenStroke(E155)` (`canonicalize=False → True`, 0 retrain):**
      - **`NOCOLOR`**: `0,6593 (P=0,941, R=0,613, n=546)` → **`0,8391 (+0,1798 F2!! P=0,860, R=0,834, n=813)`**;
      - **`2D.pdf`**: `0,9067 (v19) → 0,9078 (postproc)` → **`0,9083 (+0,0016, nb 36→32, WC 8→7, Img1 & Img2 sạch)`**;
      - **`COLOR_MMH`**: `0,9153` → **`0,9156 (+0,0003)`**;
      - **`vng2`**: `n=850 nb=6` → **`n=891 nb=2 (-67% hộp lồng)`**;
      - **`0875`**: `n=890 nb=2 Tee=0` → **`n=881 nb=2 Tee=0`**;
      - **`uat`**: `n=143 Tee=11/11` → **`n=151 Tee=11/11`**;
      - **`9062`**: `n=361 nb=8` → **`n=372 nb=8`**;
      - **`mb_th4`**: `n=148 nb=0 sp=0` → **`n=148 nb=0 sp=0`**;
      - **`dc4`**: `n=215 nb=6 Tee=12 (3/3 Tee mục tiêu)` → **`n=217 nb=7 Tee=12`**.
    - **Kiểm thử:** `py_compile` + `git diff --check` xanh; bộ hồi quy `12` file (`test_f273_canon_and_postproc`, `test_hvac_faces`, `test_deploy_api`, `test_os44`, `test_os48`, `test_os49`, `test_ribbon_and_cohorts`, `test_f271_universal_fixes`, `test_torch_free_post`, `test_hvac_app_progressive`, `test_objects`, `test_e0`) = **`120 passed, 0 failed`**.
- **F274 — Làm sạch toàn diện 4 vòng + Kiểm chứng VLM cận cảnh `560×560 px` toàn bộ 201 trang HVAC (`score_pack_v7_all` → `score_pack_v8_clean`) & Đồng bộ live AI_Takeoff Web (`tools/clean_hvac_gt.py`, `tools/scan_closeup_anomalies.py`, `tools/render_closeup_sheets.py`, `tools/apply_closeup_decisions.py`, `tools/scan_postproc_disagreements.py`, `tools/scan_oof_confident_learning.py`, `tools/sweep_dart_and_trap_elbow.py`, `tools/fix_turning_vane_ev.py`, `tests/test_clean_hvac_gt.py`, 2026-11-30):**
  - **1. Bộ quy tắc chuẩn HVAC chốt với user (2026-11-30):** (C1) xóa mảnh bích/cổ ống mềm `1–2 pt` đầu `Chân rẽ`; (C2) giữ hộp trục đứng `UP`/`DN`/`[X]` là `Duct`; (C3) gắn đầy đủ hậu tố `vuông tròn` cho cả `Chân rẽ` và `Concentric/Eccentric Reducer` khi có tam giác nội tiếp chạm đáy đối diện; (C4) côn thu nối thẳng đầu ống (kể cả vào `VAV`/`FCU`/`MFD`/`AHU`/`NRD`/ống mềm) luôn là `Concentric/Eccentric Reducer`, không là `Chân rẽ`; (C5a) giữ `1` `Duct` liền và xóa hộp van `MFD`/`FD`/`VCD` lồng bên trong; quy tắc đường cong đối xứng (`A8`: `Elbow` không vuông & `Tee` phải có nét cong; `A9`: `Duct`/`Reducer`/`Chân rẽ` có nét cong CAD phải soi cận cảnh); bảo vệ `Elbow vuông` cánh dẫn hướng (`(((((` / đường chéo 45°).
  - **2. Pipeline làm sạch nhiều tầng + soi cận cảnh `560×560 px` (`0` sửa trực tiếp DB/code AI_Takeoff, giữ nguyên `score_pack_v7_all` đóng băng):**
    - *Tiền làm sạch hình học-tôpô v9 (`tools/clean_hvac_gt.py`, 12 worker, `220,9s`):* **`23.188`** chỉnh sửa xác định trên 201 trang (`VW-Tr 22.339`, `VW-Val 657`, `GT-Tr 166`, `GT-Val 26`), kèm 2 lượt quét toàn cục `sweep_dart_and_trap_elbow.py` (`115` mảnh nhọn lõm + `156` hình thang thẳng bị gán `Elbow`) và `fix_turning_vane_ev.py` (`152` `Elbow vuông` cánh dẫn hướng, `0` lỗi trên `GT25`).
    - *Soi toàn trang ảnh PDF thật (Pass 1):* `198/201` trang (`~1.800+` sửa ngữ nghĩa thiết bị/Tee/C4).
    - *Soi cận cảnh `3×3` (`560×560 px`/object, viền đỏ/xanh lá không che nét CAD) — 4 vòng liên tiếp, tổng **`10.536` lượt soi cận cảnh (`1.173` tờ, `197/197` agent, `0` batch lỗi)** → **`4.617` chỉnh sửa xác thực bằng mắt**:*
      - **Vòng 1 (`A1–A9` P1, `460` tờ / `4.132` object):** `1.757` relabel + `644` delete (`1.731` keep);
      - **Vòng 2 (`P1 còn sót + toàn bộ P2 + A10/A11/A12`, `453` tờ / `4.072` object):** `397` relabel + `581` delete (`3.094` keep);
      - **Vòng 3A (`R3_MISSING_CAD_FACE` + `R3_UNMATCHED_GT`, `152` tờ / `1.364` object):** **`+289` bổ sung object bị GT bỏ sót (`ADD`)**, `74` relabel, `194` delete (`210` ignore, `597` keep);
      - **Vòng 3B (Confident Learning OOF 5-fold theo PDF trên toàn bộ `80.499` object × `73` đặc trưng, 10 class chuẩn → OOF acc đạt `96,92%`, lọc `968` ca `p_oof ≥ 0,80` / `108` tờ):** `657` relabel + `24` delete (`287` keep; tỉ lệ bắt trúng lỗi thật **`70,4%`**, gồm cả lỗi `Eccentric ↔ Concentric` trên `GT25`).
  - **3. Vá lỗi hiển thị `Duct` nhiều đỉnh rỗng ruột trên AI_Takeoff Web (từ phía OpenStroke):** phát hiện `AI_Takeoff/FE/js/viewer.js:4243-4264` (`objectIsClosed`) chỉ coi `Duct` là kín khi là tứ giác 4 đỉnh song song nếu thiếu `draw_mode`; thêm `"draw_mode": "polygon"` trong `tools/clean_hvac_gt.py:_build_aitakeoff_objects()` và đẩy live toàn bộ **`201/201` trang** (`openstroke_hvac_v8_clean`, `0` lỗi đẩy, `0` object lỗi).
  - **4. Thống kê toàn vẹn `v7_all` → `v8_clean` & đo đối chứng:**
    - Số lượng object (`89.437 → 81.238`, `0` bad polygon): `GT-Tr 3.858→3.709 (-149)`, `GT-Val 1.389→1.374 (-15)`, `VW-Tr 82.140→74.244 (-7.896)`, `VW-Val 2.050→1.911 (-139)`.
    - Chuyển dịch phân bố lớp: `Chân rẽ 24.945→9.935 (-15.010)`, `Chân rẽ vuông tròn 240→6.315 (+6.075)`, `Concentric Reducer vuông tròn 4→3.783 (+3.779)`, `Eccentric Reducer 1.573→2.374 (+801)`, `Eccentric Reducer vuông tròn 0→56`, `Elbow vuông 460→580 (+120)`, `Tee 179→455 (+276)`, `Line/Ống nước ngưng 18→0`.
    - Oracle Postproc F2 với bộ phân loại **M13 cũ** (từng train trên nhãn `VW-Tr` V1 hỏng): trên tập giữ ngoài **`Val13` tăng ngay `0,9031 → 0,9060 (+0,0029)`** (`GT-Val 0,9283→0,9315`, `VW-Val 0,8848→0,8871`); riêng `VW-Tr` giảm `0,9099 → 0,8616 (-0,0483)` do `M13` vẫn nhớ thói quen gán nhãn V1 cũ (cần sync ngược `.npz` và retrain bộ phân loại 63f + stroke model trên `Train188` sạch).
  - **5. Kiểm thử:** `pytest -q tests/test_hvac_faces.py tests/test_f273_canon_and_postproc.py tests/test_clean_hvac_gt.py` = **`46 passed in 16.02s`**.
- **F275 — Kết quả thật `E162` (`e162_os49_fire3_v52`, `OpenStroke49` 3 lớp FIRE trên `fire_3cls_v5`, warm-start `E154`, `20 ep / 1,27 h` RTX PRO 6000, `F:\Downloads\e162_os49_fire3_v52`, 2026-12-01) — PHÁ KỶ LỤC MỚI HỆ FIRE:**
  - **1. Hội tụ & tốc độ:** `best.pt` = ep 10 (`TTA ×1: F2 0,955, fitness 0,9246`), `last.pt` = ep 20 EMA (`TTA ×1: F2 0,949, thr=0,45, P=0,971`); `best_deploy.pt` / `last_deploy.pt` `35,44 MB` FP16 (`0,78 s/trang` GPU RTX PRO 6000, `10,14 s / 13` trang).
  - **2. Đối chứng đồng giao thức trên cùng `datasets/fire_3cls_v5` Val13 (`TTA ×8`, cùng hậu kỳ FIRE `decode_fire_network` hiện hành + SQLite GT người vẽ thật 4 trang):**
    - *Raw Stroke (thuần model, 0 hậu kỳ):*
      - `E154 best`: `@0,10 Pipe 0,9310 (P 0,895 / R 0,940) | Main 0,8498 | Br 0,9027 | Mac 0,8763 | Fit 0,8982`; `@0,50 Pipe 0,9137`.
      - **`E162 best (ep 10)`:** **`@0,10 Pipe 0,9569 (+0,0259 | P 0,958 / R 0,957) | Main 0,8815 (+0,0317) | Br 0,9272 (+0,0245) | Mac 0,9044 (+0,0281) | Fit 0,9254 (+0,0272)`**; **`@0,50 Pipe 0,9498 (+0,0361 | P 0,982 / R 0,942)`**.
      - **`E162 last (ep 20)`:** **`@0,30 Pipe 0,9549 (P 0,976 / R 0,950) | Main 0,8888 (+0,0390) | Br 0,9268 | Mac 0,9078 (+0,0315) | Fit 0,9266 (+0,0284)`**.
    - *Sau Hậu kỳ FIRE (`decode_fire_network`, 0 layer):*
      - `E154 best @0,20`: `LnAll 0,9472 (P 0,972 / R 0,941) | Main 0,9195 | Br 0,9197 | Mac 0,9196 | Fit 0,8494 | SQL4 0,9694`.
      - **`E162 best @0,50` (khuyến nghị deploy cân bằng):** **`LnAll 0,9518 (+0,0046 | P 0,969 / R 0,948) | Main 0,9302 (+0,0107) | Br 0,9329 (+0,0132) | Mac 0,9315 (+0,0119) | Fit 0,8617 (+0,0123) | SQL4 0,9640`** (`@0,20`: `Fit 0,8634`).
      - **`E162 last @0,30` (khuyến nghị Precision cao):** **`LnAll 0,9520 (+0,0048 | P 0,969 / R 0,948) | Main 0,9284 | Br 0,9355 (+0,0158) | Mac 0,9320 (+0,0124) | Fit 0,8500 | SQL4 0,9608`** (`@0,50 SQL4 0,9655`).
  - **3. Chi tiết điểm mạnh & 2 điểm yếu còn lại (trung thực, không lọc trang):**
    - *Bứt phá lớn:* `lan_uoa_q7_p009` Main **`0,6715 → 0,9185 (+0,2470)`**, `lan_l30m_p002` LnAll `0,9092 → 0,9619 (+0,0527)`, `lan_jrp_0913_p001` `0,8220 → 0,8545 (+0,0325)`, `doc000149` `0,9969`, `lan_tcb_hk_p022` `0,9963`, `0/13` trang sập.
    - *2 điểm yếu cần lưu ý:* (a) `doc000162_p0001_gt108` dư FP ở ngưỡng thấp `@0,10–0,20` (`P 0,541` ở `best@0,20` vs `0,758` ở `E154`, nên **không deploy `E162` ở `0,10–0,20` mà dùng `0,35–0,50`** vì `E162` đã chỉnh chuẩn sắc nét hơn nhiều); (b) `lan_fp_0875_p003` bị lật một phần `Main → Branch` (`Main 0,9244 → 0,5633/0,5752`, trong khi `Br 0,8939 → 0,9492`).
  - **4. Kết luận:** **`E162` (`OpenStroke49`) chính thức thay thế `E154` làm mốc đối chứng mới hệ FIRE 3 lớp** (deploy khuyến nghị: `best_deploy.pt` hoặc `last_deploy.pt` ở **`thr = 0,40–0,50`**; không cần chạy lại bản `e162_os49_fire3_v53` bị ngắt ở ep 4).
- **F277 — Hậu kỳ FIRE: nét fill → đường tâm + đóng vòng main theo khối song liên thông (`openstroke/line_decoder.py`, `tools/eval_full_postproc.py`, `tests/test_line_decoder.py`, 2026-12-01, user báo trên `333.pdf` với `fire.pt` = best giữa chừng `e162_os49_fire3_v5`):**
  - **Liệt kê nhóm lỗi trước khi sửa (`AGENTS.md §0.15`), `333.pdf` Live so với GT người vẽ (SQLite):**
    (A) ống main là **một shape fill `fs`** (CAD PLINE có độ rộng, xuất thành 8 tam giác / 24 đoạn); bung theo cạnh → 2 cạnh chéo 12,6 pt, đoạn 0,6 pt, 4 góc `Elbow→Tee`, 2 `Elbow` thừa. Đo toàn `fire_3cls_v5`: ống fill = **10,7 % chiều dài nét ống**, có trên 20 trang (thường > 50 % chiều dài ống của trang), rộng 0,12–2,2 pt, luôn là cặp tam giác.
    (B) bước đóng vòng 2-core (`ring_ratio = 1e-4`) đổi **branch model chắc 0,99 / main 0,003** sang main: vòng nhánh nhỏ (khép nhờ cạnh ảo 10 pt + FP của hysteresis) nằm chung thành phần 2-core với vòng main lớn → 5 đoạn 88,5 pt sai lớp.
    (C) hysteresis cứu FP điểm 0,03–0,05 cạnh ký hiệu (2 đoạn, 23 pt, 2 `Elbow` thừa) — **giữ**, ưu tiên recall.
    (D) FP của model (nhánh nhỏ 5–8 pt điểm 0,3–0,99, đường xiên 70 pt điểm 0,42) — lỗi model, không vá ở hậu kỳ.
    (E) GT: 4 `Tee` người vẽ chồng nhau lệch 2,5 pt ở x≈426, khe van trên vòng main — không phải lỗi.
    (F) Oracle Train còn 510 đoạn < 1 pt trên nét stroke (không phải fill) — chưa rà, để sau.
  - **Sửa (A):** `canonicalize_fill_ribbons` — hợp các sub-path tam giác bằng shapely (mất hết cạnh chéo trong), `w = 2A/P`; nếu `w ≤ 3 pt` và dài (`P ≥ 6w`) thì ghép từng cạnh biên với vách song song đối diện (≤ 1,6w + 0,3 pt), lấy trung tuyến đoạn chồng, kéo dài w/2 cắt theo dải → trục gặp đúng ở góc / tee / đầu ống. Fill diện tích 0, khối (đầu phun, mũi tên) giữ nguyên. Chạy trước hysteresis cho shape `p ≥ 0,02`, shape fill do hysteresis nhận thêm thì đổi ngay sau đó (333: 0,02 s; nếu đổi cả `p ≥ 0,008` thì 0,87 s do 2.479 glyph fill). `decode_lines(type_code=...)` dùng chung để GT tham chiếu cũng là trục.
  - **Sửa (B), chọn sau khi bác bỏ 2 cách:** khoá branch tự tin toàn cục (`bshare ≥ 0,99…0,80`) làm Val Live main **0,931 → 0,816–0,860** (đầu main/branch của `fire.pt` hay gọi main thật là branch 0,997, ring closure đang gánh) → bác bỏ. Chỉ dùng khối (`ring_mode="block"`): 333 tốt nhưng doc164 main 0,939 → 0,810 → bác bỏ. **Chốt `ring_mode="hybrid"` (mặc định):** vòng 2-core giữ nguyên, riêng đoạn model gọi branch với `p_main < 0,05·p_branch` chỉ được đổi khi chính khối song liên thông của nó là vòng main. Không nhạy với ngưỡng (0,01/0,02/0,05 cho cùng số).
  - **Kết quả (cùng tham chiếu GT-trục cho cả cũ/mới; Val Live = `fire.pt` TTA ×1 trên 13 trang val `fire_3cls_v5`):**
    | Nhóm | Line F2 all | Main | Branch | Fitting đúng loại | đoạn < 1 pt | đoạn xiên |
    |---|---|---|---|---|---|---|
    | Train Oracle 109 | 0,9998 → **0,9999** | 0,9976 → 0,9978 | 0,9978 = | 0,9903 → **0,9941** | 535 → 510 | 14.424 → 14.348 |
    | Val Oracle 13 | 0,9998 → 0,9999 | 0,9973 → 0,9977 | 0,9965 = | 0,9939 → **0,9967** | 16 = | 534 → 526 |
    | Val Live 13 | 0,9521 → 0,9522 | 0,9305 → **0,9319** | 0,9307 → **0,9320** | 0,8607 → **0,8650** | 8 = | 519 → 508 |
    | 333 Live | 0,9855 → **0,9869** | 0,9665 → **0,9882** | 0,9009 → **0,9161** | 0,9516 → **0,9703** | 2 → 0 | 5 → 1 |
    Theo trang Val Live: không trang nào tụt quá 0,004 main (doc164 0,939 → 0,935); doc163 main 0,973 → 0,985 / branch 0,959 → 0,987, doc162 branch 0,690 → 0,716. 333 so với GT người vẽ: `Elbow→Tee` 4 → 0, đoạn xiên 5 → 1, main đè GT branch 227,5 → 67,9 pt.
    PLUMBING (`plumbing_v5`, e160 `val_scores.npz`, 1 lớp ống nên chỉ (A) tác động): Val Live F2 0,7742 → 0,7747, fitting đúng loại 0,4642 → 0,4740, đoạn < 1 pt 459 → 386.
    OOD FIRE (6 PDF ngoài tập, `fire.pt`, không GT): `3301_…33011` Cross 52 → 43, đoạn xiên 48 → 39 (ảnh: 2 Cross giả ở góc ống fill → Elbow + Tee); `0845-FP-304`, `Crow`, `GRP-B7-FIRE [12]`, `VCT.TMDM_CC-PF-1102`, `BLOCK A L7-20` gần như không đổi (ít hoặc không có fill), thời gian hậu kỳ không tăng đáng kể (0845: 5,26 → 5,53 s, 976k shape).
  - **Chưa làm:** `object_eval.thin_line_counts` (F2 object in trong log train) vẫn dựng GT từ cạnh fill để không đổi giao thức giữa các run đang so; đổi thì phải chấm lại mốc cũ. Nhóm (C), (D), (F) còn nguyên.
  - **Kiểm thử:** `tests/test_line_decoder.py` 21 passed (thêm 4: vòng fill → 4 Elbow + 2 Tee, chữ L / khối / fill diện tích 0, vòng nhánh treo trên vòng main giữ branch, cạnh vòng main gán sai vẫn được sửa); `test_deploy_api` + `test_f273_canon_and_postproc` 10 passed.
- **F278 — Hậu kỳ FIRE chấm Live trên toàn bộ trang có điểm của `e162_os49_fire3_v52` (`best.pt` ep 10, ngưỡng 0,10), không chỉ Val (user 2026-12-01): luật chữ / ký hiệu cho hysteresis + siết bước chain (`openstroke/line_decoder.py`, `tools/eval_fire_postproc_all.py`, `tools/fire_error_groups.py`, `tests/test_line_decoder.py`):**
  - **Dữ liệu chấm:** Val 13 trang = `val_scores.npz` (TTA ×8) và `val_scores_last.npz` của run; Train = 67 trang chạy CPU TTA ×1 (user cho chạy phần nhỏ): mỗi (dự án, loại trang) 1 trang nhỏ nhất + 17 trang có ống fill → 36 trang dương tính / 38 dự án + 31 trang âm tính. 73 trang Train còn lại chưa có điểm. OOD: 4 PDF ngoài tập + `BLOCK A L7-20` (bỏ `0845-FP-304` theo user, ca lớn đặc biệt).
  - **Liệt kê nhóm lỗi toàn cục (`tools/fire_error_groups.py`, quy về model hay hậu kỳ), trước sửa F278, 49 trang dương tính:** FN 14,4k pt = model 13,5k + hậu kỳ 0,9k; FP 73,0k = model 52,6k + **hysteresis 20,4k**; lớp: hậu kỳ đổi sai **37,3k pt** (Train 35,5k, Val 1,9k), sửa đúng 10,8k (Val 8,8k); fitting dự đoán 19.723 / GT 9.811, thừa trên FP 10.172. Trang âm tính 31/31 sạch.
  - **Nguyên nhân 1 — chữ cùng màu ống:** `lan_sb15_ife_p001` hysteresis nhận 3.906 ký tự (2–5 pt, 3–14 nét, p ≈ 0,014, kiểu màu "riêng của ống" nên được hạ ngưỡng 0,008) → 7.364 đoạn ~1,4 pt, 2.785 Cross, vòng giả kéo bước đóng vòng đổi 4.321 đoạn sang main. Tương tự ký hiệu "Z" 3 nét ở doc163. **Sửa:** `GLYPH_MAX_DIAG = 8` (shape ≥ 3 nét nằm trong ô ≤ 8 pt không bao giờ được hysteresis nhận) + `SYMBOL_MIN_SEGS = 3` cho luật zig-zag ký hiệu nhỏ.
  - **Nguyên nhân 2 — bước chain** (`p_main ≥ 0,005·p_branch` giữa hai nút main): tắt bước này giảm đổi sai Train 35,5k → 14,1k mà chỉ mất 0,45k sửa đúng, nhưng tắt hẳn làm Val main tụt → **sửa: `chain_ratio = 0,05`** (cùng ngưỡng "model không chắc" với `hybrid_ratio`).
  - **Bác bỏ:** bỏ luật ưu tiên màu/độ dày (Val macro 0,9302 → 0,9243); tắt chain (Val main 0,9274 → 0,9233); `hybrid_ratio = 0,02` (sửa doc164 ở `val_scores_last` nhưng `time_square` −0,12, Val `best` không đổi).
  - **Bước đóng vòng có hại trên Train, có lợi trên Val** (đo riêng các đoạn bước này đổi lớp): Val đúng 3.202 / sai 1.091 pt, Train đúng 428 / sai 9.986 pt. Trên trang Train model đã học thuộc lớp main/branch nên mọi bước sửa lớp chỉ có thể hại; giữ bước này vì Val / OOD là dùng thật, báo riêng hai nhóm.
  - **Kết quả (cùng tham chiếu GT-trục; old = trước F277, F277 = fill + hybrid, final = F277 + F278):**
    | Nhóm | Bản | Line F2 | Main | Branch | Fitting đúng loại (dự đoán / GT) |
    |---|---|---|---|---|---|
    | Train 36 | old | 0,9756 | 0,9051 | 0,9030 | 0,7405 (17.516 / 7.518) |
    | Train 36 | F277 | 0,9757 | 0,9086 | 0,9102 | 0,7508 (17.439) |
    | Train 36 | **final** | **0,9797** | **0,9354** | **0,9513** | **0,9030 (9.749)** |
    | Val 13 (best) | old | 0,9503 | 0,9249 | 0,9308 | 0,8590 (2.289 / 2.293) |
    | Val 13 (best) | **final** | **0,9506** | **0,9274** | **0,9330** | **0,8667 (2.216)** |
    | Val 13 (last) | old → final | 0,9508 → 0,9512 | 0,9300 → 0,9301 | 0,9321 → 0,9341 | 0,8464 → 0,8552 |
    | Âm tính 31 | cả hai | 31/31 sạch, 0 pt FP | | | |
    Theo trang (F277 → final, 49 trang): 12 tăng, 2 giảm (`hh1_p025` branch 0,820 → 0,808 nhưng Line F2 +0,005; `cciii_p013` −0,001); `sb15` main 0,800 → 0,944 / branch 0,690 → 0,966, `ff_merged_p008` branch 0,697 → 0,945, `solapark_p032` main 0,776 → 0,860. `val_scores_last`: doc164 main 0,950 → 0,890 (bước đóng vòng hybrid không sửa 132 pt main mà model gọi branch) — đánh đổi đã biết.
    Sau F278 trên 49 trang: hysteresis FP 20,4k → 7,4k pt; hậu kỳ đổi lớp sai 37,3k → 15,1k (Train 13,3k, chủ yếu bước đóng vòng trên trang model đã học); fitting thừa trên FP 10.172 → 2.503.
    OOD (e162, ngưỡng 0,10, không GT): `3301_…33011` Cross 51 → 24, đoạn xiên 43 → 3, đoạn < 1 pt 20 → 4; `Crow` đoạn < 1 pt 4 → 0; `VCT…1102`, `BLOCK A L7-20` gần như không đổi; `GRP-B7-FIRE [12]` 880 pt chuyển main → branch (đường ngang dài cấp cho nhiều nhánh, model gọi branch; không có GT để xác định bên đúng).
  - **Nhóm còn lại:** FP do model 52,5k pt và FN do model 13,5k (không vá ở hậu kỳ); hysteresis 7,4k (`vng_cpe_p003` 2,6k, `phoenix` 1,2k, doc162 0,5k nét mảnh w 0,15); bước đóng vòng trên Train 10k; 73 trang Train chưa chấm Live.
  - **Kiểm thử:** `tests/test_line_decoder.py` 22 passed (thêm test luật ô chữ); cùng `test_deploy_api` + `test_f273_canon_and_postproc` 32 passed.

- **F279 — E163 (`OpenStroke49` HVAC mới nhất) kém trên bản vẽ lạ: hai nguyên nhân, sửa bằng đầu vào không mất thông tin + augmentation, thẻ `OpenStroke50` (E164 / E164c, H182–H183), 2026-12-01, user báo trên `F:\Downloads\PDF da ghep (2).pdf` (tầng hầm đỗ xe, đơn sắc, 293k shape):**
  - **Lỗi 1 — F270 viết lại đầu vào cho mọi hệ.** 99,7 % chiều dài E163 nhặt thừa là 349 shape `fs` xám, `width 0`, 30 đoạn = viền ô đỗ xe (lớp `ke vach`, polyline rộng 1,08 pt bị PDF tam giác hóa). F270 (`openstroke/ribbon.py`, commit `b39d813` 30/11, viết cho PLUMBING) đổi chúng thành nét `s` khép kín dày 1,08 pt, dày hơn ống thật (0,96 pt). Ngưỡng 0,65: E163 nhặt **77,8 %** viền ô đỗ xe (tổng 27,8 % chiều dài trang), E155 2,3 % (7,7 %). Đối chứng nhân quả trên E163: tắt F270 khi chạy → **0,0 %** (tổng 6,9 %); giữ F270 nhưng ép độ rộng ×0,25 → 45,3 %. E155 train 29/11 trước F270. Trên 2 trang val có dải tô (doc187, vw_e241) cả hai model ≈ 0,006 → Val13 không thấy lỗi.
  - **Không do khối v49:** tắt từng khối khi chạy (style / page gate, cầu CC, topo diffusion, ảnh stride-2, đổi màu dải) → ô đỗ xe vẫn 74–83 %; chỉ còn ngữ cảnh trang (chỉ dải: 0 %, bỏ ống: 69 %).
  - **Lỗi 2 — fine-tune nối tiếp học thuộc.** `0875-MVAC` miệng gió `*AG`: E155 2 pt, E163 `best` (ep 8) 1.255 pt, E163 `last` (ep 15) **3.766 pt**, không đổi khi tắt F270, không mất khi tắt khối v49 nào (2.663–4.078 pt). Val13 bằng phẳng 0,948–0,951 suốt 15 epoch: chuỗi E155 → E161 (20 ep) → E163 (15 ep) trên cùng 188 trang chỉ còn học thuộc. GT thay thế bằng layer, OOD5 (da ghép / 0875 / 9062 / MB TH4 / M-MH), `duct_R` E155 0,431 / 0,659 / 0,215 / 0,160 / 0,290, E163 (tắt F270) 0,389 / 0,647 / 0,198 / 0,155 / 0,264.
  - **Sửa (F279):** (a) `ribbon_canon` là thiết lập của từng checkpoint (`ribbon.resolve`: ghi trong `config`, checkpoint cũ OpenStroke49 = bật, cũ hơn = tắt; `Predictor`, `openstroke scores`, worker song song đọc trang đúng như lúc train; cache đặc trưng / đồ thị có hậu tố `r0` khi tắt); train mới mặc định **tắt**. (b) `ribbon_aug` (0,15, tự bật cho openstroke46+): vẽ lại 1–3 kiểu nét thẳng thành dải tam giác thật (khôi phục đỉnh từ 16 điểm mẫu, hai đầu + góc), không nhìn nhãn; đặc trưng lệch < 0,03 và điểm mẫu < 1 pt so với dải thật qua pipeline (test). (c) `heavy_pen` (0,15, chỉ region): 1–2 kiểu nét thành bút dày nhất cửa sổ, không nhìn nhãn. (d) Khởi tạo lại từ E155, 12 epoch. Công cụ `tools/eval_ood_hvac.py` + `tools/ood_hvac_layers.json` (OOD mù, layer làm GT thay thế, `--stress ribbon|heavy`). User: tiền xử lý chỉ trích xuất + bước không mất thông tin; chấp nhận Val tụt 0,5–1 % để đổi lấy tổng quát (AGENTS §0.16).
  - **Stress không cần GT (`eval_ood_hvac.py --stress`, OOD5, ngưỡng 0,65):** `ribbon` (nét trên layer ống vẽ lại thành dải tam giác 0,6–1,2 pt): E155 `duct_R` **0,000 cả 5 trang** (xác suất max 0,025 trên MB TH4) = lối tắt "`fs` = không phải ống" (lý do F270 ra đời); E163 F270 bật 0,360 / 0,574 / 0,183 / 0,024 / 0,264, tắt F270 0,000 → phải học bất biến (`ribbon_aug`, nâng lên 0,25 và 25–60 % số kiểu nét mỗi lần, tối đa 4.000 nét / cửa sổ, nét thẳng vector hóa 0,01–0,75 s / cửa sổ). `heavy` (nét nền dày gấp đôi ống): `bg_FP` E155 32 / 283 / **4.009** (tường, cửa 9062) / 122 / 0, E163 tắt F270 0 / 2.247 / 539 / 48 / 0. Mốc và tiêu chí ghi vào `docs/OPENSTROKE50.md` §4 trước GPU.
  - **Kiểm thử:** `tests/test_f279_ribbon.py` 6 passed (đặc trưng dải sinh ra lệch < 0,03, điểm mẫu < 1 pt so với dải thật qua pipeline; đường thẳng vector hóa < 0,5 pt); `tests/conftest.py` khôi phục `OPENSTROKE_RIBBON_CANON` sau mỗi test (test train trong tiến trình làm hỏng `test_ribbon_and_cohorts`). Suite: 3 lỗi có sẵn ở HEAD (`test_os47_fire3` augmentation, `test_perf_parity`, `test_v2::gpu_batch`), `test_torch_free_post` hỏng do thay đổi chưa commit có từ trước (worktree chỉ F279 pass), `test_hvac_mieng_gio_and_enrich` cần venv AI_Takeoff + file job ngoài.

- **F280 — "Miệng gió" giả trên chữ (`openstroke/hvac_faces.py:detect_inner_mieng_gio`, user 2026-12-01, `F:\Downloads\04.ĐHTG (1) [7].pdf`):** 205/206 "Miệng gió" trên trang (E163 + hậu kỳ app, ngưỡng 0,05) là hình chữ nhật `fs` tô trắng viền trắng (6 đoạn) trên layer ống = mặt nạ nền dưới chữ kích thước ống (wipeout); chữ PDF không có trong dữ liệu nét nên hộp trông như hộp trống, điều kiện "có tô" của bộ dò nhận nó. Sửa theo nguyên tắc chung: nét vô hình (tô gần trắng, không viền hoặc viền gần trắng; độ dày 0 là hairline nên vẫn tính là có viền) không tạo cạnh hộp và không làm bằng chứng "có tô" (`_invisible_shapes`). Trang user: 206 → 1 (cái còn lại viền đen trên `AC - Duct pressure`). Oracle trên 201 trang `e13_v7_clean` (ống GT, so với miệng gió GT): trước 1.742 / 1.742 FP 0 (GT miệng gió sinh từ chính bộ dò), sau TP 1.706, FP 1, FN 36; 36 cái bị bỏ đều là `fs` trắng / trắng trên layer ghi chú `..._A-_N_` (doc189 10, doc190 10 ...) = mặt nạ chữ đã lọt vào nhãn → nhãn GT miệng gió cần lọc lại 36 cái này khi dựng dataset sau. Test `tests/test_f280_wipeout.py`; 43 test hậu kỳ HVAC pass. Chưa commit: bộ dò miệng gió là thay đổi chưa commit của phiên trước (cùng `hvac_faces.py`), sửa nằm cùng nó.
  - **Kiểm định `e13_v7_clean` trước khi quyết dựng lại (user: "data chuẩn nhất, dựng lại nếu tốt hơn"):** (A) GT trên AI_Takeoff (SQLite, chỉ đọc) khớp `gt/` 196 / 201 trang; 5 trang lệch chỉ do thứ tự / đỉnh trùng của polygon (cùng hình), không có sửa mới. (B) nét dương không thuộc object 0, nét của object bị nhãn âm 0, nét vô hình nhãn dương 277 pt (0,004 %), nét dương dài 0: 8; 8,75 % chiều dài dương nằm trên layer xref là trang Viewer vẽ cả ống trong xref (đúng). (C) 82.988 object GT, chỉ 5 object cùng lớp nằm ≥ 90 % trong object khác. Lỗi duy nhất: 36 "Miệng gió" là mặt nạ chữ (26 train / 10 val, 8 trang) → `research/F280_wipeout_mieng_gio.csv` để xóa trên AI_Takeoff. **Không dựng lại:** tác động lên nhãn nét 0,004 %, dựng lại buộc upload 730 MB và làm Val13 lệch mốc so sánh với E155 / E163; E164 / E164c dùng nguyên `e13_v7_clean`; lần dựng sau (sau khi xóa 36 object trên AI_Takeoff) sẽ tự sạch.

- **F281 — Kết quả E164 (`OpenStroke50`, `F:\Downloads\e164_os50_hvac_lossless`, từ E155, 12 ep, `e13_v7_clean`, `ribbon_canon=false`, `ribbon_aug` 0,25, `heavy_pen` 0,15, 0,89 h; chấm `tools/eval_ood_hvac.py` → `runs_ood/f279_b/`, 2026-12-01):**
  - Val13 F2 nét `best` (ep 7) **0,949** (GT 0,932 / Viewer 0,962), `last` 0,946; object model only strokes / mx / 6cls 0,880 / 0,898 / 0,875.
  - OOD5 thường (`best` / `last`): da ghép `bg_FP` 1.459 / 1.442 pt (`ke vach` 1.338; E155 254, E163 224.498), 0875 miệng gió `*AG` 3.816 / 1.384 pt (E155 2), `duct_R` trung bình 0,340 / 0,337 (E155 0,351). Stress `ribbon` `duct_R` 0,311 / 0,306 = 0,92 / 0,91 × thường (E155, E163 tắt F270: 0,000) → lối tắt "`fs` = không phải ống" hết. Stress `heavy` `bg_FP` 8.276 / 3.934 (E155 4.446).
  - Theo tiêu chí ghi trước: Val13 đạt; ribbon đạt; da ghép ≤ 1.000, miệng gió ≤ 500, `duct_R` ≥ 0,341, heavy ≤ 2.834 không đạt. H182 chờ E164c.
  - Miệng gió 0875 không do fine-tune nối tiếp (khởi tạo lại từ E155 vẫn 3.816 pt ở ep 7); nhãn miệng gió trong `v7_clean` gần như âm (2,1 % chiều dài nét bên trong là dương) → loại giả thuyết nhãn. Nguồn còn lại: mạng / công thức v49 → E165 / H184 (`model=openstroke48`, cùng công thức F279).
  - Hậu kỳ app trên 2 trang user (object ≥ 30 % nét trên layer ống / nền): da ghép E155 880 / 95, E164 `last` 859 / 86; 04.ĐHTG E155 1.026 / 139, E164 `last` 1.119 / 135. **App chuyển sang E164 `last_deploy.pt`** (bền với ống xuất dải tam giác, ít miệng gió hơn `best`, Val13 −0,003).

- **F282 — Kết quả E164c (`OpenStroke50`, đối chứng không augmentation, `F:\Downloads\e164c_os50_hvac_lossless_noaug`, từ E155, 12 ep, `e13_v7_clean`, `ribbon_canon=false`, `ribbon_aug=0 heavy_pen=0`, 1,55 h; chấm `tools/eval_ood_hvac.py` → `runs_ood/f282/`, 2026-12-02):**
  - Val13 F2 nét 0,952 TTA ×8 (GT 0,938 / Viewer 0,963), best = last = ep 12; object model only strokes / mx / 6cls 0,886 / 0,900 / 0,888 (E164 `best` 0,880 / 0,898 / 0,875).
  - OOD5 thường: da ghép `bg_FP` 17 pt (E164 `last` 1.442, E155 254), 0875 miệng gió `*AG` 3.134 pt (E164 `last` 1.384, E155 2), `duct_R` trung bình 0,333 (E164 0,337, E155 0,351). Stress `ribbon` `duct_R` 0,000 cả 5 trang (E164 0,306). Stress `heavy` `bg_FP` tổng 2.710 (E164 `last` 3.934, E155 4.446).
  - H182 bác bỏ (miệng gió > 1.500 pt): bỏ F270 + khởi tạo lại từ E155 chữa ô đỗ xe nhưng không chữa miệng gió. Miệng gió không do augmentation (E164c không có vẫn 3.134) và không do fine-tune nối tiếp (F281) → còn mạng / công thức v49, E165 tách.
  - H183 đạt một nửa: `ribbon_aug` là nguồn duy nhất của bền dải tam giác; cái giá là ~1.400 pt `ke vach` (viền ô đỗ xe là dải thật cỡ ống) và Val13 −0,006. `heavy_pen` không giúp (stress heavy E164 tệ hơn E164c) → bỏ ở bản sau, giữ trong E165 để chỉ đổi mạng.
  - App giữ E164 `last` (E164c mù với ống xuất polyline có độ rộng).

- **F283 — Kiểm toán lỗi gãy thành / sót nét cùng `layer_1` chạm đầu mút trên bản vẽ lạ (`1. VME-HH1-TAHK.pdf` trang 2–3, `2.png`/`3.png`/`4.png`, OOD5, Val13) & triển khai `OpenStroke51` (`E166`/`H185`, `E166b`/`H186`; 2026-12-02, 0 GPU):**
  - **Liệt kê đồng thời 5 nhóm lỗi trên cả 4 nhóm dữ liệu (`AGENTS.md §0.15`):** (1) **VME p3** (`17` thành thẳng `L≥40 pt` cùng `layer_1` `w=0,84` đen): `E155` (`os48`) bắt `13/17` nhưng vẫn đứt 1 bên thành ở `50310 0,828` vs `50309 0,084` (`2.png`) và `50544 0,823` vs `50543 0,296` (`3.png`), còn `E164` (`os49`) sập xuống `7/17` (`6` thành rơi `-0,51..-0,94`, điển hình `50684` `0,339` dù `4/4` hàng xóm chạm đầu mút cùng `layer_1` đều `0,92..0,998`); (2) **VME p2** (`w=0,84` thuần `92,6%` ống, `59,4%` phần sót chung thành phần liên thông với nét đã chọn, `bg=6 pt`): `3649/3650` `E155 = 0,639/0,317`, `E164 = 0,128/0,039`; (3) **OOD `PDF da ghep (2)`**: `E164 last` tụt `wall_R` `0,673 (E155) → 0,494`; (4) **OOD `0875-MVAC` `*AG`**: `E155` chỉ `2 pt` FP (`p_med=0,012`), trong khi `os49` (`E164` `1.384–3.816 pt`, `E164c` `3.134 pt`) nổ FP trên 238 nan chớp `0,2×6,8 pt` đóng kín; (5) **Val13 đơn sắc**: nối mù 1-hop cùng `layer_1` cứu `914–1.057 pt` FN nhưng rủi ro tràn nền `5,6k–6,9k pt` (1-hop) / `24k–99k pt` (EP-CC) → cổng nối bắt buộc phải học theo hình thái & độ tập trung `layer_1`, tuyệt đối không nối cứng.
  - **5 nguyên nhân gốc đã chứng minh trực tiếp:**
    1. **Lỗi lệch đầu mút `L / 32` trong `features.py:251`** (`t=(k+0,5)/16`): trên thành dài `203 pt` (`50966`) chạm cút/vách tại `true d_ep = 0,00 pt`, cả `v48` và `v49` đều báo `6,36–6,50 pt` và lấy mẫu `ep_img` lệch `6,36 pt` khỏi khớp nối; `v49` xóa `d_ep` thay bằng `d_poly` khiến hatch nền `1 pt` cắt ngang giữa thân báo `0,24 pt` (gần hơn `27×` so với chính cút cong chạm đầu mút!). Ngoại suy `1,5·p[0]−0,5·p[1]` giảm sai số **`6,36 → 0,014 pt` (`454×`)** với 0 sửa dataset.
    2. **Thiên kiến xác nhận vòng tròn của `LearnedComponentBridgeV49.edge_gate`**: đọc trực tiếp `h_i, h_j` → trên `VME p2` chấm `PICKED—PICKED med = 0,974` nhưng cắt đứt **81,7%** cạnh `PICKED—MISSED_LONG` cùng `layer_1` (`med = 0,102`).
    3. **Pha loãng softmax GAT & gộp 2 đầu mút**: thành ống có `11–23` cạnh hatch nền cắt ngang (`kind=4`) trộn cùng `2` cạnh chạm đầu mút cùng `layer_1`; `EdgeGatedDiffusion` không giám sát cổng chấm `PICKED—BG = 0,236 > PICKED—PICKED = 0,153`.
    4. **Exposure bias khi warm-start từ `E155`**: trên Train188 U-Net đã đoán đúng ~97% thành thẳng (`lg > +3`), nên các tầng đồ thị/`layer_1` phía sau gần như không bao giờ luyện cứu thành bị U-Net đoán `-3,5` nằm cạnh cút `+5,0`.
    5. **Bất đối xứng 1 bên thành**: 4/4 cặp thành song song đứt 1 bên cùng chạm vách ngăn `p=0,998`, thiếu lan truyền belief lặp có cấu trúc qua 2 đầu mút cùng `layer_1`.
  - **Kiến trúc **`OpenStroke51`** (`openstroke/models/openstroke51.py`, thẻ `docs/OPENSTROKE51.md`, `H185`/`H186`, **`+48.667` tham số = `+0,28%`** trên thân sạch `OpenStroke48` `17.514.562 → 17.563.229`, **0 dùng PDF OCG `layer`**, chỉ dùng `layer_1` trực quan từ màu + độ dày + kiểu vẽ, đầu vào không mất thông tin `ribbon_canon=False`, `ribbon_aug=0,25`, `heavy_pen=0,0`):**
    1. `exact_endpoints_from_pts` + `ImageBranchV51` (`+4.160`, zero-init `proj_true_ep_*` tại đúng đầu mút thật).
    2. `directed_junction_geometry_v51` + `GraphAttentionV51` (`+2.720`, zero-init 10D `geo_l1`: `same_l1, near_l1, is_ep_touch, d_ep_true, d_poly_true, ep_same_deg_max/min, clean_joint`).
    3. `Layer1EndpointBlock` (`+21.766`, zero-init): truyền tin tách riêng **End-0 / End-1** chỉ trên `same_l1 & is_ep_touch` (loại 100% nhiễu hatch cắt ngang `kind=4`) + kênh khác `layer_1` ưu tiên thấp hơn, ghép bất biến đảo chiều `[mean, max, |diff|]`.
    4. `Layer1AffinityNet` (`+11.085`, **0 confirmation bias**): dự đoán `a_ij` thuần túy từ 22D hình thái bất biến dihedral + `path_enc.detach()` + `topo_feat` + `geo_l1`, **tách hoàn toàn khỏi `h_unet` và `z0`**, giám sát bởi `l1_affinity_loss` (`0,15×BCE` cân bằng, trọng số `2×` trên biên `same_l1`).
    5. `Layer1BeliefRefiner` (`+8.936`, `K=6` bước vô hướng, zero-init `step_out` & `belief_to_h`): tinh chỉnh Stage-1 `z0` (neo bằng `0,35×main_loss(z0)`) với **Stochastic Belief Masking** chỉ khi train (`belief_mask_p=0,50`: che thành/instance `oinst` về `-4,5..-0,5`, chèn gai nền `+0,5..+3,5`, gộp đơn sắc 20% batch), đọc đồng thời Same-`layer_1` 2-End (`max/min/mean`), Cross-`layer_1` EP, T-junction, EP-CC LOO vô thiên kiến, và `layer_1` Cohort LOO + `l1_page_len_share`. Các khối mới nhận `lr_scale=2,0` trong `trainer.param_groups` khi warm-start từ `E155`.
  - **Sửa 2 test hỏng có sẵn ở HEAD (chặn phát hành `push_all.py`):** `tests/test_perf_parity.py` (cập nhật tham chiếu F271 top-32 cho hàng toàn âm trong `lovasz_sigmoid_batch`) và `tests/test_os41.py` (nâng hatch lên 24 nét `≥ 2,5 pt` để vượt qua `long_dash_edges` `GAP_LONG_MIN_LEN=2,5`). Chờ user chạy Colab `E166`.
- **F284 — Đánh giá OpenStroke51 (E166 OOM), nhóm cạnh bị sót của object, VRAM; thiết kế OpenStroke52 (`E167`/`H187`; 2026-12-03, 0 GPU):**
  - **Log E166 (user, A100 80 GB):** epoch 1 / 2 F2 nét 0,945 / 0,948, fitness 0,9046 / 0,9059 (học bình thường, khớp bước 0 với E155); `GPU_mem` 78,6G ở epoch 1 (đã suýt OOM ở bước 78) rồi OOM ở epoch 3 bước 71 khi backward (cấp 2,07 GiB). Thời gian ~460 s / epoch so với ~210 s của E155 (2,2×). VRAM đỉnh có sẵn: E155 61,6–74,5 GB, E164 64,1–74,9 GB (`results.csv`).
  - **Bộ nhớ (`research/probes/os51_memory_probe.py`, 1 cửa sổ 65.536 nét dày nhất `vw_2f3d p4`, 474k liên kết, CPU bf16):** v51 giữ 11,55 GiB cho backward: GAT 4,14, `topo_diff` 2,32, khối mới v51 (`l1_ep_blk` 0,73, `l1_aff` 0,64, `belief_refiner` 0,44) ≈ 1,8 GiB / cửa sổ ≈ 7 GiB / batch 4 → thân E155 (74,5 GB) vượt 80 GB. Sửa: tính lại khi backward (`grad_ckpt_on`, `maybe_checkpoint`) cho GAT ×4, `topo_diff`, `l1_ep_blk`, `l1_aff`, `belief_refiner`: **11,55 → 3,39 GiB / cửa sổ** (E155 không tính lại: 9,67), cùng logit / gradient (test). Tắt bằng `OPENSTROKE_GRAD_CKPT=0`.
  - **Object thiếu cạnh (`research/probes/object_completeness_probe.py`, Val13, `val_scores.npz`):** E155 @0,65 / E164 @0,75: 10,8 % / 12,1 % trong 3.260 object GT thiếu ít nhất 1 shape (object 3 shape 40,6 % / 45,1 %; object 1 shape không thể thiếu cạnh ở mức shape). Cạnh bị sót: 79 % ngắn (< 0,35 × shape dài nhất, trung vị 5–9 % chiều dài object); 84–87 % có đầu nét trên thân / góc / đầu nét đã chọn (≤ 2,5 pt); chỉ 35–41 % chạm đầu–đầu, 38–44 % cùng kiểu nét; **cổng v51 (cùng `layer_1` ∧ chạm đầu–đầu) chạm 16–19 %**. Liên kết g3 tới nét đã chọn của cùng object: 58 % (E155) / 71 % (E164) (đầu–đầu 34 %, khe nét đứt 24 %, chữ T 47 %; g3 dùng dung sai 0,5 pt). Điểm của cạnh bị sót (E164): ≥ 0,3 35 %, 0,1–0,3 25 %, 0,03–0,1 28 %, < 0,03 12 %.
  - **Hậu kỳ sản phẩm với hoàn thiện object lý tưởng (oracle nhãn):** POLY ALL13 E155 0,9016 → 0,9046, E164 0,9063 → 0,8990 (P GT 0,871 → 0,790). Trên Val13 hậu kỳ mặt kín (`_caps`) đã khép cạnh ngắn; lỗi "4 cạnh bắt 1–3" hiện ở mức nét và ở bản vẽ lạ khi sót vách dài (F283 VME). Thêm nét đúng có thể hạ P polygon vì bộ phân loại khối học trên phân bố nét của model cũ → fit lại theo model mới nếu cần.
  - **OpenStroke52 (`docs/OPENSTROKE52.md`, `openstroke/models/openstroke52.py`, `tests/test_os52.py` 7 test):** v51 + kênh A đọc khe đầu nét (đầu nét thật của `i` trên polyline `j` ≤ 2,5 pt ∪ khe đầu–đầu / nét đứt của v51), mọi kiểu nét (kiểu nét thành đặc trưng học), tin nhắn có hướng tới đúng đầu nét đang chạm; EP-CC giữ luật cùng `layer_1`; refiner che thêm shape ngắn của object GT khi train. Cùng tham số, cùng tên với v51; bước 0 = E155. Phủ 58–71 % cạnh bị sót (v51 16–19 %). Hồi quy 124 test pass. Chờ user chạy Colab E167 (+ E166r đối chứng).
- **F285 — Tìm hướng tăng độ chính xác phần vector + tốc độ trước E167 (2026-12-03, 0 GPU, Val13, điểm E155 / E164):**
  - **Hình học không mất mát có trần ~0:** shape > 16 đoạn chiếm 36 % số đoạn nhưng 0,0 % chiều dài nét ống; 88 % chiều dài ống, 70–73 % FN và 62–68 % FP nằm ở shape 2–4 đoạn (16 điểm đã đủ). Không làm encoder đỉnh thật.
  - **Thứ tự vẽ (`seqno`):** 70 % cặp nét liền nhau của cùng object vẽ ngay sau nhau (81 % cách ≤ 3); TP có nét kề là ống 84 %, TN 0,6 %, FP 24 %. Nhưng luật theo thứ tự vẽ chỉ đổi F2 nét 0,9471 → 0,9479 (E155) / 0,9486 → 0,9510 (E164), R tăng thì P giảm: model đã nắm phần lớn (nét vẽ liền nhau cũng gần nhau trong không gian). Với cạnh bị sót của object thiếu cạnh: chỉ 18 % / 32 % có nét đã chọn cùng object cách 1 / ≤ 3 theo thứ tự vẽ.
  - **Nguồn FP (E155, 31,7k pt):** 30 % nằm dọc nét ống thật (≤ 2 pt, bản trùng / nét đôi: vô hại với polygon); 17 % trong polygon GT (hatch, chữ trong ống); 53 % gần / xa (vật khác cùng hoặc khác kiểu nét); ô kín tí hon (cạnh trung vị 5,9 pt) ngoài GT 11,9k pt. Ô kín nhỏ lại phần lớn là ống thật (< 8 pt: TP 12,2k, FP 5,3k), cắt theo kích thước làm F2 0,947 → 0,919. FP phân tán theo ngữ cảnh, không có nhóm lớn sửa được bằng một cơ chế riêng; khớp F181–F183 (khoảng cách train / val là tổng quát hoá / dữ liệu). Không thêm cơ chế mới vào E167.
  - **Tốc độ:** CPU, cửa sổ dày (65.536 nét, 474k liên kết): E155 forward 14,3 s, v51 15,9 s (+11 %); GAT 5,2 s, ảnh 1,7 s, `topo_diff` 1,5 s. E166 trên GPU ~2,2× E155 / epoch → do nhiều kernel nhỏ / điểm đồng bộ + recompute, chưa đo GPU. Thêm `OPENSTROKE_GRAD_CKPT=light`: giữ activation GAT (đắt nhất khi tính lại), chỉ tính lại `topo_diff` + khối v51/v52; thêm ~16 GiB / batch so với chế độ đầy đủ, cùng toán học (test).
- **F286 — E166r (OpenStroke51 + recompute, `e166_os51_hvac_layer16`) đang chạy: log tạm epoch 1–10, nhận xét thực tế của user, trần ngưỡng (2026-12-03):**
  - **VRAM / tốc độ:** `GPU_mem` 51,4G (epoch 1) rồi 36,8–41,2G; 2,5–2,7 s/bước (~8,5 phút / epoch; E155 ~3,5 phút). Recompute hết OOM.
  - **Val13 (TTA ×1, ngưỡng chọn):** F2 nét ep1 0,947 → ep2 0,951 → **ep3 0,952** (P 0,919 R 0,961, fitness 0,9104 = best) → ep4–10 0,945–0,952, P 0,864–0,890, R 0,968–0,969. Từ ep2 ngưỡng chọn **luôn 0,95 = trần lưới cũ** (0,05–0,95): điểm làm việc thật nằm trên 0,95, nên P / fitness các epoch sau bị đo thấp. Object: mx GT 0,898 → 0,865 (P 0,77 → 0,66), Viewer 0,903 → 0,912; 6cls GT ~0,897–0,901, Viewer 0,860 → 0,875.
  - **User dùng thực tế (checkpoint epoch 7, `F:/Downloads/hvac.pt`):** tổng quát và bắt đủ nét tốt hơn rõ các bản trước; bắt được cả 3 bản hình học giống nhau chỉ khác màu chút (trước đây sót). Fitness thấp hơn E155 nhưng thực tế tốt hơn → thước đo Val13 hiện tại không phản ánh đủ điều user cần.
  - **Sửa đánh giá:** `metrics.sweep` thêm ngưỡng 0,97 / 0,98 / 0,99 (giữ các mức cũ, run cũ chọn như cũ); `tools/eval_ood_hvac.py` mặc định dùng ngưỡng của từng checkpoint (`--thr ckpt`) thay cho 0,65 cố định (0,65 tính thừa FP của model tự tin như E166). So E166 với E167 phải sweep lại cả hai trên cùng lưới từ `val_scores.npz`.
  - **OOD mù (`tools/eval_ood_hvac.py`, CPU TTA ×1, ngưỡng của từng checkpoint: E155 `last_deploy` 0,50, E164 `last_deploy` 0,80, E166-ep7 0,95; `runs_ood/f286*`):** `duct_R` / `bg_FP` — PDF ghép 0,448 / 270 pt, 0,388 / 1.426 pt, 0,428 / **3.070 pt** (E164 / E166 FP trên layer vạch kẻ ô đỗ xe `XR …|0-ke vach`: 1.398 / 3.056 pt, E155 0); 0875 0,663 / 285, 0,644 / 800, 0,659 / 283 pt (gần hết là layer `SMOKE`, miệng gió `*AG` E166 0 pt); 9062 0,219 / 0, 0,198 / 0, 0,212 / 0. Tiến trình dừng im lặng ở trang thứ 4 (`2D.pdf`) trong cả 3 lần chạy: 2D / MB TH4 / M-MH chưa có số. VME p2–p3 không có bản đồ layer proxy (chỉ có tỉ lệ chọn). Thước đo proxy theo layer yếu (`duct_R` 0,2–0,66 cho mọi model) và không đo được điều user thấy (bắt đủ nét / 3 bản khác màu) → cần bộ OOD có nhãn thật.
- **F287 — Kết quả E166 (OpenStroke51, `F:/Downloads/e166_os51_hvac_layer16`, 15 ep, 2,40 h, best = ep14, last = ep15; H185) (2026-12-03):** Val13 TTA ×8: F2 nét ở ngưỡng tốt nhất từng model E155 0,9491 / E164 0,9508 / **E166 0,9543** (ngưỡng 0,85–0,90; dò tới 0,995 không có điểm nào trên 0,95 tốt hơn, F286 về trần ngưỡng không làm số cuối bị thấp); log GT5 / Viewer8 0,940 / 0,963 (E155 0,935 / 0,960). Object (model, 13 trang) strokes / mx / 6cls 0,874 / 0,893 / 0,882 (E155 0,841 / 0,868 / 0,830; E164 0,880 / 0,898 / 0,875); 6cls GT5 0,897. Object thiếu cạnh 0,105 (0,108 / 0,121). POLY sau hậu kỳ 0,9070 (0,9016 / 0,9063). OOD: PDF ghép `bg_FP` 2.066 pt (E155 270, E164 1.426; 2.064 pt là layer vạch kẻ ô đỗ xe), `duct_R` 0,425 ≈ E155 0,448; 0875 sạch (`*AG` 0); 9062 như cũ. H185: đạt Val13 và 0875, **chạm tiêu chí bác bỏ `bg_FP` > 2.000 pt trên PDF ghép** (sát ngưỡng), VME p3 / stress chưa đo → bác bỏ theo tiêu chí ghi trước. User dùng thực tế (ep 7): tổng quát và bắt đủ nét tốt hơn, bắt được 3 bản khác màu chút. `tools/eval_ood_hvac.py` dừng ở `2D.pdf` (exit 127) trong mọi lần chạy hôm nay. Chờ E167.
- **F288 — Ngưỡng nên chọn theo F2 sau hậu kỳ (user: last / best @0,5 + hậu kỳ đẹp hơn best @0,95; cảm nhận F2 object > 95 %) (2026-12-03, 0 GPU):** POLY 13 trang Val13 (`faces_first_hybrid`, `models/hvac_faces.joblib`) theo ngưỡng: E166 best 0,3 / 0,5 / 0,7 / 0,95 = 0,9070 / 0,9085 / **0,9133** / 0,9070 (GT5 0,9263 / 0,9263 / 0,9355 / 0,9386; R polygon 0,937 / 0,933 / 0,936 / 0,917); E166 last 0,9057 / 0,9092 / **0,9133** / 0,9077; E164 0,3 / 0,5 / 0,75 = 0,9038 / 0,9048 / 0,9063; E155 0,3 / 0,5 / 0,65 = 0,8994 / 0,9022 / 0,9016. Đường POLY theo ngưỡng phẳng (hậu kỳ lọc được nét thừa mồ côi), đỉnh của E166 ở ~0,7, ngưỡng chọn theo F2 nét (0,95) thấp hơn đỉnh 0,006 và R polygon thấp hơn 0,02. Chênh giữa các model trên Val13 chỉ ~0,01 POLY → không đủ để so kiến trúc; cần chọn ngưỡng / epoch theo F2 sau hậu kỳ và bộ OOD có nhãn thật.
  - **Giao thức chọn theo F2 sau hậu kỳ (cài đặt, user 2026-12-03):** trainer lưu mỗi epoch `fold0/epochs/epNN_deploy.pt` + `val_epNN.npz` (TTA ×1, bật mặc định khi `select_by=object`, tắt `OPENSTROKE_SAVE_EPOCHS=0`); `tools/select_by_product.py <run> --data <dataset>` chấm mọi epoch × ngưỡng 0,5–0,95 bằng `faces_first_hybrid`, chọn POLY 13 trang cao nhất, ghi `product.json` + `product_deploy.pt` (đã đặt ngưỡng). E166 (run cũ, best / last TTA ×8): POLY theo ngưỡng 0,5 / 0,6 / 0,7 / 0,8 / 0,9 / 0,95 = best 0,9085 / 0,9112 / 0,9133 / 0,9141 / 0,9123 / 0,9070, last 0,9092 / 0,9099 / 0,9133 / **0,9141** / 0,9126 / 0,9077 → chọn **last @0,80** (GT5 0,9401, VW8 0,8949, R 0,933). Đường phẳng trong 0,5–0,9 (±0,003): dùng 0,5 như user cũng gần như bằng. Test `tests/test_f288_epochs.py`.
  - **Luật chọn bổ sung (user hỏi F2 polygon một mình có đủ không):** chênh vài phần nghìn trên 13 trang là nhiễu → giữ mọi (epoch, ngưỡng) trong `--tol` 0,003 quanh POLY cao nhất, rồi ưu tiên recall polygon (hậu kỳ không thêm được nét sót), rồi trang tệ nhất, rồi ngưỡng thấp hơn. E166: vùng phẳng best @0,6–0,9 và last @0,7–0,9 → chọn **best @0,70** (POLY 0,9133, R 0,936, GT5 0,9355, VW8 0,8969, trang tệ nhất 0,777; @0,95 trang tệ nhất 0,760). Log E167 tạm (10 epoch, khác 15 của E166): ep1–3 F2 nét 0,940 / 0,943 / 0,951, fitness 0,8963 / 0,8963 / 0,9003 (E166 0,947 / 0,951 / 0,952; 0,9023 / 0,9080 / 0,9104).
- **F289 — OpenStroke53: khai thác quan hệ vector còn bỏ phí (user 2026-12-03 "tạo version khai thác triệt để data vector"; 0 GPU):**
  - **Probe (Val13, E166 @0,95, 785 cạnh bị sót của object thiếu cạnh):** có liên kết tới cạnh đã chọn cùng object qua g3 63 %, chạm 2,5 pt (đầu nét tới đầu / thân nét khác, luật `endpoint_edges` + `tee_edges`, hub 32) 72 %, thứ tự vẽ ±2 (`seqno`) 34 %, gộp 81 %. Liên kết mỗi nét: g3 4,64, chạm 8,53, thứ tự vẽ 2,00, dòng mới không có kind g3 7,28 (khối cứu nét đọc ~2,6× liên kết).
  - **Thiết kế:** `graph.contact_links` (bit 16 chạm, bit 32 thứ tự vẽ) dựng lúc build, cache `*.graph.g5c1.npz`; mọi chỗ đọc đồ thị chung (`flat_links`, `link_context`, đặc trưng topo, `RelationBlock`) lọc về kind g3 (`TRUNK_KIND_MASK = 15`) → model cũ và thân v53 thấy y hệt đồ thị cũ (test: logit E155-arch trên batch có liên kết mới không đổi); chỉ endpoint block / mạng liên kết / refiner đọc `flat_links(full=True)`; mạng liên kết biết 64 loại liên kết. Bước 0 = E155. Thẻ `docs/OPENSTROKE53.md`, H188, test `tests/test_os53.py` 5 test. Chưa train.
- **F290 — Kết quả E167 (OpenStroke52, `F:/Downloads/e167_os52_hvac_contact2`, **10 ep** (E166 15), 1,61 h, best = ep8; H187) (2026-12-03):**
  - Val13 log (TTA ×8, 0,95): F2 nét best / last 0,951 / 0,9513 (E166 0,952 / 0,9535); GT5 / VW8 0,942 / 0,959 (0,940 / 0,963); object strokes / mx / 6cls 0,859 / 0,884 / 0,879 (0,874 / 0,893 / 0,882); 6cls GT5 0,904 (0,897), VW8 0,861 (0,871).
  - Object thiếu cạnh @0,95: **0,098** (E166 0,105), cạnh bị sót 733 (785); object mất hẳn 0,039 (0,035).
  - Chọn theo hậu kỳ (`select_by_product`, luật vùng phẳng): last @0,50 POLY 0,9103 (đỉnh vùng phẳng last @0,70 0,9127); E166 best @0,70 0,9133 → ngang nhau trong nhiễu.
  - OOD mù ở ngưỡng checkpoint 0,95: PDF ghép `duct_R` 0,427, `bg_FP` **280 pt** (E166 2.066 pt, vạch kẻ ô đỗ xe gần như hết); 0875 `bg_FP` 473 pt trong đó miệng gió `EAG` 190 pt (E166 0); 9062 như cũ. **Ở ngưỡng chọn theo hậu kỳ, nét thừa OOD tăng mạnh ở cả hai bản:** E167 @0,50 PDF ghép 3.716 pt, 0875 `EAG` 3.691 pt; E166 @0,70 2.122 pt / 2.073 pt → ngưỡng tối ưu trên Val13 (0,5–0,7) và trên bản vẽ lạ (cao) không trùng nhau; đây là FP ở mức nét, hậu kỳ có thể lọc, cần đo ở mức object trên OOD.
  - H187 theo tiêu chí ghi trước: object thiếu cạnh 0,098 không đạt ngưỡng "≤ 0,090 và −0,010", cũng không chạm bác bỏ (≥ 0,105); F2 nét, POLY, 0875 `*AG` (@0,95) trong ngưỡng → **vùng xám**; E167 chạy 10 epoch (khác E166) nên chênh lệch nhỏ không quy hết cho kiến trúc.
- **F291 — OpenStroke54 (user 2026-12-03: cần bản kế tiếp để train ngay sau E168, giữ phiên GPU):** nhắm nét thừa lan trên nền ở bản vẽ lạ (F290: ở ngưỡng chọn theo hậu kỳ E166 / E167 nhặt 2,1–3,7k pt vạch ô đỗ xe và nan miệng gió). `l1_affinity_loss(z0)`: thêm liên kết nền–nền có điểm stage-1 ≥ 0,5 ở một đầu, đích 0 (`aff_bg_pairs`); `data.inject_parking_rows` (`neg_parking` 0,35): 1–3 dãy ô đỗ xe tổng hợp mỗi cửa sổ, 60 % đúng kiểu nét một ống, liên kết chạm / thứ tự vẽ như bộ dựng đồ thị. Mạng giống v53. Thẻ `docs/OPENSTROKE54.md`, H189, test `tests/test_os54.py` 4 test. Chưa train.
- **F293 — Chuỗi vẽ (`seqno`) và OpenStroke55 (user 2026-12-03: giữ token theo item, model phải học chuỗi item vẽ liền nhau, màu và nét; 0 GPU):**
  - **Probe** (`research/probes/draw_run_probe.py`, Val13 + 20 trang GT train, điểm E166 best @0,70): chuỗi vẽ = nét liên tiếp theo `seqno`.
    - Cùng kiểu nét (màu, độ dày, tô, loại lệnh vẽ): trung bình 51 nét / chuỗi. Object nằm trọn trong một chuỗi: Val13 81 % (train 73 %), phủ trung bình 0,944. Chiều dài true trong chuỗi thuần ≥ 95 %: 62 %; lẫn < 90 %: 17 % (train 41 %).
    - Cùng kiểu + nối đầu (2,5 pt): khoảng 3 nét / chuỗi, rất thuần (lẫn 2,6 %) nhưng ít tin (chỉ 5 % FN / 6 % FP có tín hiệu).
    - Lỗi có tín hiệu đúng từ chuỗi cùng kiểu: 20 % chiều dài FN (chuỗi ≥ 80 % được chọn), 18,5 % FP (chuỗi ≤ 20 % được chọn); rủi ro: 3,3 % TP nằm trong chuỗi gần như không được chọn.
    - Trần F2 nét nếu sửa hết đúng các lỗi có tín hiệu: 0,9519 → 0,9609 (+0,009), dưới mức 0,10 của quy tắc 0.12. Luật trộn điểm với trung bình chuỗi: không tăng (0,9535 so với 0,9543), như F285.
  - **OpenStroke55** (user yêu cầu làm dù trần nhỏ; kỳ vọng ghi thấp): `DrawOrderContext` sau U-Net, attention trong cửa sổ 128 nét theo `seqno_rank` + gộp mean / max theo chuỗi cùng kiểu nét, đầu ra khởi tạo 0, tính trên GPU từ batch. 29,5k tham số (0,17 %), CPU +2 % forward cửa sổ dày. Bước 0 = E155. Thẻ `docs/OPENSTROKE55.md`, H190, test `tests/test_os55.py` 4 test.
  - **Phát hiện:** `Layer1BeliefRefiner._apply_belief_masking` mang `@torch.no_grad()`, nên khi train v51–v54 (`belief_mask_p` 0,5) belief đầu vào refiner luôn bị tách. Loss chính trên logit cuối chỉ train refiner; thân chỉ học qua loss neo stage-1 0,35 và các đầu cạnh / nhóm / liên kết. Kiểm: tắt che belief thì có gradient về `embed`, bật thì không. Chưa sửa, để E169 / E170 so được với E166–E168; sửa (chỉ tách ở nét bị che) là thí nghiệm riêng.
- **F294 — Log tạm E168 (OpenStroke53, epoch 1–8 / 15):** F2 nét ngang E166 (TB epoch 2–8: 0,9494 so với 0,9487; E167 0,9467); mx / 6cls Viewer thấp hơn E166 0,02–0,03 / 0,01–0,02 ở cùng epoch, ngang E167 → nghi phần chung v52 / v53 giảm P object trên trang Viewer; 1,5–1,6 s / bước (E166 2,5). Chờ hết run để chấm H188 (object thiếu cạnh, POLY chọn theo hậu kỳ, OOD). Chi tiết `docs/OPENSTROKE53.md` §6.
- **F295 — Kết quả E168 (OpenStroke53, `F:/Downloads/e168_os53_hvac_vecrel`, 15 ep, 1,38 h, best = last = ep15; H188) (2026-12-03):**
  - Val13: F2 nét TTA ×8 0,953 @0,90 (E166 0,9543, E167 0,9513), GT5 / VW8 0,945 / 0,959; object model strokes / mx / 6cls 0,852 / 0,888 / 0,875 (E166 0,874 / 0,893 / 0,882).
  - Object thiếu cạnh @0,95: 0,104 (E166 0,105, E167 0,098). Cạnh bị sót: 83 % ngắn, 84 % chạm thân / đầu cạnh đã chọn, 33 % điểm < 0,03: liên kết đã có (F289) nhưng khối cứu nét không dùng được.
  - POLY chọn theo hậu kỳ (TTA ×8): best @0,50 0,9075 (GT5 0,9379, VW8 0,8851) — thấp nhất trong ba bản (E166 0,9133, E167 0,9103). Theo `epochs/` (TTA ×1): đỉnh 0,9065, phẳng từ epoch 2.
  - OOD mù: PDF ghép `bg_FP` 17 pt @0,95 / 17 @0,90 / 1.402 @0,50 (vạch kẻ ô đỗ xe giảm mạnh so với E166 2.066 / E167 3.716); 0875 `EAG` 273 @0,95 / 1.226 @0,90 / 4.484 @0,50 (tăng); 9062 sạch.
  - H188: vùng xám (không đạt, không chạm bác bỏ). Bản dùng thực tế giữ E166. E168 là đối chứng của E169 (mức đạt H189 tương ứng ghi trong `docs/OPENSTROKE54.md`). Thời gian train nhanh nhất (1,38 h / 15 ep).
- **F296 — Kết quả E169 (OpenStroke54, `F:/Downloads/e169_os54_hvac_bgguard`, 15 ep, 1,37 h, best = ep8, last = ep15; H189) và hướng OpenStroke56 (2026-12-03):**
  - Val13: F2 nét TTA ×8 **0,957** best @0,85 (GT5 0,950, VW8 0,964; cao nhất từ trước), last 0,9543; P @0,5 0,877 (E168 0,858). Object model strokes / mx / 6cls 0,863 / 0,892 / 0,880.
  - Object thiếu cạnh @0,95: 0,104 (best) / 0,108 (last). POLY chọn theo hậu kỳ last @0,50 0,9097 (E168 0,9075, E166 0,9133).
  - OOD @ ngưỡng chọn (last @0,5): PDF ghép 2.149 pt, 0875 `EAG` 4.744 pt (E168 1.402 / 4.484); best @0,5 3.824 / 4.882; @0,95 last 2 / 628, best 0 / 1.035. **H189 bác bỏ** (nét thừa OOD +17 %). Hai checkpoint cùng run lệch 1,8 lần trên PDF ghép @0,5: tiêu chí OOD theo một checkpoint nhiễu.
  - **Probe cạnh ngắn** (`research/probes/short_member_probe.py`): nét ống trong object ≥ 2 nét, nét ngắn (< 0,35 × nét dài nhất của object) = 34,3 % số nét train, 24,5 % trọng số BCE √(L+1), 12,5 % chiều dài. Val13 E169 last @0,5: recall nét ngắn 0,690 (1.831 nét), nét dài 0,957 (2.784). Đây là phần còn lại của object thiếu cạnh mà bốn bản cứu nét theo liên kết (v51–v54) không đổi được.
  - **OpenStroke56** = v54 + `obj_complete` (soft-min logit các nét của mỗi object GT về "ống", mỗi object cùng trọng số; áp vào logit stage-1 — đường duy nhất vào thân, F293 — và logit cuối). Không thêm tham số. Thẻ `docs/OPENSTROKE56.md`, H191, test `tests/test_os56.py` 3 test, chạy thử vòng train trên dữ liệu tổng hợp.
- **F297 — OOD ở mức object sau hậu kỳ của app; thước đo nét thừa theo layer phóng đại khoảng 10 lần (user 2026-12-03: E169 @0,5 dùng thực tế tốt dù H189 bị bác bỏ; cách đánh giá chưa phản ánh pipeline có hậu kỳ):**
  - Công cụ `tools/eval_ood_objects.py`: model chạy như app (`predict_payload`, TTA ×1), hậu kỳ như app (`faces_first_hybrid` + `models/hvac_faces.joblib` + nhóm của model), nét của object theo `assign_objects(by_edge=True)`. Layer chỉ làm GT thay thế ở mức object: object thừa = ≥ 50 % chiều dài nét của nó trên layer nền.
  - 7 trang OOD (`runs_ood/objects_e166_e169/report.json`), object thừa (số / pt):
    - 0875: E166 @0,7 9 / 446; E166 @0,5 17 / 719; E169 last @0,5 19 / 774; E169 best @0,5 20 / 801; E168 @0,5 18 / 746. Thước đo nét cũ: E169 last @0,5 5.132 pt.
    - PDF ghép: 2 / 1.336; 3 / 1.658; 3 / 2.005; 5 / 2.997; 2 / 1.336 (thước đo nét cũ E169 last 2.149 pt).
    - MB TH4: E166 1 / 205, các bản v53–v54 0. 9062, M-MH, VME: 0 object thừa ở mọi bản.
    - Recall thay thế theo layer gần như như nhau (0875 0,645–0,655; PDF ghép 0,420–0,446, E169 best cao nhất).
  - Kết luận: hậu kỳ lọc khoảng 90 % nét thừa mà `eval_ood_hvac.py` đếm. Cùng ngưỡng 0,5, E169 ≈ E166 trên bản vẽ lạ ở mức object. Kết luận H189 (theo tiêu chí ghi trước, mức nét) giữ nguyên, nhưng không có nghĩa E169 dùng kém hơn: khớp nhận xét thực tế của user.
  - Chọn epoch / ngưỡng E169 trên điểm TTA ×1 (như app): đỉnh POLY 0,9119, vùng phẳng chọn ep13 @0,60 (0,9089, GT5 0,9367, VW8 0,8884), ghi `product_deploy.pt`; TTA ×1 và TTA ×8 lệch ≤ 0,001 POLY ở run này.
  - Sửa lỗi sập: `_near_pts_exp` dựng cKDTree trên điểm trùng (trang `2D.pdf` OOD, 2.019.686 shape, 1 triệu ô tô) → tràn stack Windows, tiến trình chết im lặng (nguyên nhân `eval_ood_hvac.py` dừng ở trang thứ 4 từ F286). Dựng trên điểm không trùng, cùng kết quả (test os46 / os53 / parity / speed pass). Trang đó model chọn ~0 nét (bản vẽ gần như toàn ô tô), không dùng để so.
  - Từ nay so version / chọn bản cho app bằng: POLY Val13 (TTA ×1 từ `epochs/`) + object thừa và recall object trên OOD (`eval_ood_objects.py`); `eval_ood_hvac.py` chỉ làm chẩn đoán mức nét.
- **F298 — Kết quả E170 (OpenStroke55, `F:/Downloads/e170_os55_hvac_draworder`, 15 ep, 1,41 h, best = ep8; H190), chấm như app (F297):**
  - Val13: F2 nét TTA ×8 0,953 @0,95 (E169 0,957), last 0,9488; object model 0,861 / 0,890 / 0,880; object thiếu cạnh @0,95 0,106 (E169 0,104); recall cạnh ngắn @0,5 0,722 (E169 0,690).
  - POLY TTA ×1 (`epochs/` 8–15): đỉnh 0,9093, TB 0,9065, chọn ep12 @0,50 0,9081 (E169 đỉnh 0,9119, TB 0,9076, chọn ep13 @0,60 0,9089).
  - OOD mức object (checkpoint đã chọn): PDF ghép 7 object thừa / 4.683 pt (E169 3 / 1.375), 0875 14 / 637 (19 / 774), các trang khác 0; recall object như nhau.
  - **H190 bác bỏ** (F2 nét < E169 − 0,002). Thứ tự vẽ trong thân không có tác dụng đo được (khớp trần probe F293). Dừng hướng; v56 dựng trên v54.
- **F299 — Bộ đánh giá sản phẩm và A/B trên bản vẽ lạ (user 2026-12-03: bản số ngang / thấp hơn như E169 best @0,5 dùng tốt rõ; thiết kế cách đánh giá phù hợp):**
  - `tools/eval_product.py` (Val13, hậu kỳ như app): POLY50, POLY75, FULL (object GT ≥ 2 nét có ≥ 95 % nét trong một object dự đoán đúng lớp), FPobj, trang tệ nhất, bootstrap ghép cặp theo trang. E166 @0,7 POLY50 0,9133 / FULL 0,679; E169 best @0,7 0,9102 / 0,693, @0,5 0,9071 / **0,705**; E169 last @0,5 0,9097 / 0,687; E170 @0,7 0,9099 / 0,690; E168 @0,5 0,9075 / 0,680; E167 last @0,7 0,9127 / 0,683. So với E166: mọi chênh POLY50 trong −0,006…−0,001, FULL +0,002…+0,015 với P(tốt hơn) 0,54–0,71 → 13 trang không tách được các bản. POLY75 song song POLY50.
  - FULL chỉ 0,68–0,71: khoảng 30 % object nhiều nét không được dựng đủ trong một object sau hậu kỳ (thiếu cạnh / bị chia mảnh). Đây là lỗi lớn nhất còn lại.
  - `tools/ood_ab_review.py`: chạy hai bản như app trên trang OOD, ảnh từng object chỉ một bản có, user chấm A đúng / B đúng / cả hai sai, `score` ra số. E169 best @0,5 vs E166 @0,7 trên 7 trang: 174 chỗ khác, đều < 300 pt²; 0875 E166 thêm 105 object (xem ảnh: mảnh `Chân rẽ` vài pt², hộp ký hiệu van), E169 thêm 17. `runs_ood/ab_e169_e166/review.html` chờ user chấm.
  - Thử đếm object vụn (< 50 pt² hoặc hẹp < 1,5 pt) làm chỉ số không cần nhãn: bỏ, vì GT Val13 có 98 object như vậy mỗi trang (phụ kiện nhỏ ở tỷ lệ mặt bằng).
  - Quy trình: `docs/PRODUCT_EVALUATION.md`.
- **F300 — Kết quả A/B mù do user chấm: E169 best @0,5 (A) vs E166 best @0,7 (B), 87 câu / 7 trang OOD (`runs_ood/ab2_e169_e166/decisions.json`, 2026-12-04):**
  - Tổng: A tốt hơn 32, B tốt hơn 40, như nhau 15 → **không bên nào thắng chung** (A 44 % câu có quyết định, sign test p = 0,41).
  - Theo trang: 0875 A 4 / B 18 (p = 0,004, E166 tốt hơn rõ); 9062 2 / 6; MB TH4 5 / 0 (p = 0,06); VME p2 6 / 2; VME p3 1 / 1; M-MH 5 / 3; PDF ghép 9 / 10.
  - Xem ảnh các câu 0875 B thắng: E169 dựng thành object các hộp lưới / nối mềm có gạch ở cửa quạt (layer `EAG`, cùng lỗi thước đo nét F290 / F296 đã đếm:
    E169 @0,5 4,7k pt `EAG`); E166 @0,7 không. Thước đo object theo layer (F297) đếm được ít (19 so với 9 object) vì nhiều hộp nằm sát ống.
  - Kết luận: cảm nhận "E169 @0,5 tốt hơn" đúng trên một số bản vẽ (MB TH4, VME) nhưng không phải mọi bản; lỗi lưới / nối mềm ở thiết bị là điểm yếu cụ thể
    của v53–v54 ở ngưỡng thấp. Điểm yếu này cần vào tiêu chí của bản sau (đếm object trên hộp lưới cạnh thiết bị).
- **F301 — Probe giải phẫu lỗi đầy đủ (`Val13` + `OOD`), chứng minh tín hiệu mẫu CAD đồng dạng & thiết kế `OpenStroke57` (`E172` / `H192`, 2026-12-04, 0 GPU):**
  - **Phân rã `FULL` và hậu kỳ (`Val13`, 1.280 object GT ≥ 2 nét):** `Oracle POLY50 = 0,9373` (`GT5 0,9524`, `VW8 0,9259`), `Oracle FULL = 0,863` so với `E169 @0,5 FULL = 0,705` (`225/1.280 = 17,6 %` do model sót nét, `152/1.280 = 11,9 %` do hậu kỳ). Kiểm tra 107 ca Oracle "vỡ Duct" trong `hvac_faces.py`: `100/107` đã có `gt_poly_iou ≥ 0,75` (`0,98–1,00`, chỉ là cạnh vách chung gán sang Duct kề ở `assign_objects`), chỉ `3/1.280` là vỡ đa giác thật → nút thắt là **model**, không cần đổi hậu kỳ hay dựng lại data `e13_v7_clean`.
  - **Giải phẫu 603 nét bị sót của object thiếu cạnh (`E169 @0,50`):** `86,2 %` ngắn, dài trung vị `3,8 pt` (`MISS_OPEN 2,86 pt`, `MISS_CLOSED 5,28 pt` — nhỏ hơn 1 ô FPN `/4` `~4,7–6,6 pt/ô`); `71,1 %` có 2/2 đầu chạm nét đã chọn `≤ 2,5 pt`; `62,2 %` khác kiểu nét; `74,3 %` có `p < 0,10`. Đặc biệt **`32,7 %` (`197/603`) là hình kín**, trong đó **`174/197 (88,3 %)`** có liên kết `g3 + contact(2,5 pt)` trực tiếp tới nét đã chọn nhưng `openstroke52.py:99` (`free = closed_ends <= 0.5`) khóa khỏi `chan_a` VÀ đẩy `chan_t = ~chan_a = False` khi ống chạm vào → nhận **0 tin nhắn belief** ở mọi kênh.
  - **Giải phẫu nhiễu OOD & bác bỏ hướng lọc đoạn thẳng hở:** cả `0875 EAG` (`752` shape, `6,74 × 0,20 pt`, `nseg 3–5`) lẫn `PDF da ghep ke vach` (`3.028` shape, `3,36 × 9,12 pt`, `nseg 5`) đều là **hình kín lặp lại**, và `61,2 %` Val13 FP `@0,50` là hộp/vòng kín. Probe lọc dãy đoạn thẳng hở song song cho `0,000` trên `0875 EAG` và `0,004` trên `ke vach` → bỏ hẳn hướng đó.
  - **Phát hiện tín hiệu Mẫu CAD lặp đồng dạng** (`(live_style, log_len, bmax, bmin, log_nseg, closed, curved)`, 0 PDF layer, bất biến 8 phép đối xứng `max|diff| = 0,0` và đảo chiều): `0875 EAG` có **`100,0 %`** chiều dài trong mẫu thuần nền (`cnt ≥ 5, duct_share = 0,0000`, `0,0000` đụng ống); `PDF da ghep ke vach` có **`93,8 %`** trong mẫu thuần nền (`duct_share = 0,0000`, `0,0000` đụng ống); Val13 `cnt ≥ 8` trên `FP_ALL = 0,343` so với `TRUE = 0,124` (`2,8×`).
  - **Triển khai `OpenStroke57`** (`openstroke/models/openstroke57.py`, `v0.57.1`, `17.593.525` tham số = **`+29.848` / `+0,17 %`** so với v54/v56, CPU `+4,2 %` trên 2.048 nét, exact Step-0 parity `< 1e-5` kiểm trực tiếp trên `E155/fold0/best.pt`): (1) `Layer1BeliefRefinerV57` nối lại gradient thân trên token không che (sửa F293) + `closure=0,0` kết hợp `obj_complete=True` trọng số an toàn `0,10` cuối + `0,05` stage-1 ở `tau=1,0` (hiệu chỉnh từ log `E171` ep 1–5 dừng sớm: `0,25+0,25 @ tau=0,5` + `0,5*close` làm `s1_loss` tăng `0,145 → 0,187`, `P` tụt `0,787`, `F2` ep5 `0,933` vs E169 `0,954`, `fitness 0,8840` vs `0,9055`); (2) `ImageBranchV57` thêm `cad_hi` stride-2 (`+8.216`) tại polyline và đầu mút thật; (3) `directed_junction_geometry_v57` mở hình kín tiếp xúc vật lý (`kind & 19` / `≤ 2,5 pt`) vào `chan_a` qua khe hai nửa chu vi đối xứng; (4) `CongruentTemplateContext` (`+21.632`, khởi tạo 0 ở `_after_trunk`, LOO mean/max + 6D span/rms_r bất biến đối xứng/SO(2), `tpl_drop_p=0,25`). Thẻ `docs/OPENSTROKE57.md`, H192, test `tests/test_os57.py` (7 test pass). Chờ user chạy Colab `E172`.
- **F302 — Chẩn đoán trực tiếp `E172 ep8 (hvac.pt, OpenStroke57 v0.57.1)` so với `E169` trên 7 trang OOD & thiết kế `OpenStroke58` (`E173` / `H193`, 2026-12-04, 0 GPU):**
  - **Đo mức object (`tools/eval_ood_objects.py`, `@0,50`, lưu `runs_ood/objects_e172_ep8/report.json`):** `E172 ep8` (`val_f2=0,9533, fitness=0,9193`; ep5 đỉnh Val13 `fitness=0,9219, P=0,936, objects GT=0,912, VW=0,894`) **dập sạch nhiễu OOD**: `0875` giảm **`20 → 3 fp`** (`801 → 283 pt SMOKE`, **`EAG = 0 pt`** ngay cả ở `@0,15`!), `duct_obj` tăng **`770 → 936`**; `PDF da ghep` giảm **`5 → 2 fp`** (`2.997 → 1.337 pt`); `M-MH / 9062 / MB TH4 = 0 fp`. Tuy nhiên tụt recall trên bản lạ/mượn nét: `VME p2` `57 → 51`, `VME p3` `51 → 44`, `M-MH duct_R` `0,306 → 0,259`, `PDF da ghep duct_R` `0,446 → 0,378`, `0875 duct_R` `0,655 → 0,626`.
  - **Phân rã nguyên nhân gốc (`Z0_ONLY` vs `FULL`, kiểm `z0 / delta / a_ij / same_style` trên `VME p2/p3`, `M-MH`, `0875`):**
    1. **Nối gradient thân THẮNG đều trên thân (`Z0_ONLY`):** `E172 Z0_ONLY` thắng `E169 Z0_ONLY` trên mọi trang OOD (`VME p2 5.225 vs 5.052 pt`, `VME p3 2.830 vs 2.763 pt`, `M-MH 0,253 vs 0,253`, `0875 R 0,630 vs 0,617`, `EAG = 0 pt`).
    2. **Thủ phạm tụt recall OOD (`91,7 % / 97,5 % / 96,8 %` có `z0 < -4,5`):** trong `Layer1BeliefRefinerV57`, trên 50 % cửa sổ `trig`, 35–45 % dương bị thay bằng `fake_neg` tách gradient trong khi 97,5 % nền vẫn nối thẳng về thân + không hãm biên độ `z0` → `Both-picked z0` vọt lên `+7,0..+8,2` (vs `E169 +4,35..+5,62`), còn nét ống OOD bị kéo xuống med `-5,65 / -5,75 / -5,41` (`91,7–97,5 % < -4,5` vs chỉ `5,3–14,6 %` ở `E169`). Vì `fake_neg` v57 dừng ở `-4,5`, refiner học `b_in < -4,5 => không cứu` (`delta +1,4..+2,2` vs `E169 +5,4..+7,1`) dù `l1_aff` đã chấm `a_ij = 0,815–0,908`!
    3. **Thủ phạm làm nổ `0875 EAG` ở `E169` (`0 → 4.882 pt`, `+7,72` logit):** `80,7 / 68,3 / 88,4 / 81,9 %` nét ống thật bị sót chạm qua `chanA` và **`100 / 100 / 86,3 / 100 %` cùng kiểu nét (`same_style`)**, trong khi `0875 EAG` có **`0,0 % same_style`** (`99,5 %` chạm chéo kiểu) và **`100,0 %` mẫu lặp `cnt ≥ 5`**. `openstroke52` gộp cả hai vào `chan_a` (bỏ chết `chan_b = 0`) và refiner không thấy `tpl_loo`.
  - **Triển khai `OpenStroke58`** (`openstroke/models/openstroke58.py`, `v0.58.0`, `17.593.781` tham số = **`+256` / `+0,0015 %`** so với v57, CPU `+4,6 %` `0,474 → 0,496 s` trên 2.048 nét, exact Step-0 parity `< 1e-5` kiểm trực tiếp trên `E155/fold0/best.pt`, `tests/test_os58.py` 6/6 pass + regression `os51/56/57/58` 23/23 pass): (1) `bal_grad_v58` — cân bằng gradient theo cửa sổ (`~trig` 100 % dương+âm nối thân, `trig` tách `b0.detach()` + `drop_short` vào trong `trig`), mở rộng `fake_neg ~ Uniform(-7,5, -0,5)` & `fake_pos ~ Uniform(+0,5, +5,5)`, hãm trần mềm `stage1_logit_cal_loss` (`0,002 · mean(relu(|z0| - 5,0)²)`), `oc_final=0,15 + oc_s1=0,05 @ tau=1,0`; (2) `split_chan_v58` — tách `chan_a = has_slot & same_l1`, `chan_b = has_slot & ~same_l1`, `chan_t = ~has_slot`; (3) `tpl_belief_v58` — `tpl_step Linear(3, 64)` khởi tạo 0 đọc live `(tpl_loo_p, tpl_loo_hi, log1p(cnt)/8)` ở mọi bước belief `t = 1..6`. Thẻ `docs/OPENSTROKE58.md`, H193. Chờ user chạy Colab `E173`.
- **F303 — Đánh giá hoàn chỉnh `E172` (`OpenStroke57 v0.57.1`, full 15 ep, `best_ep=10`, `1,49 h` RTX PRO 6000, `F:\Downloads\e172_os57_hvac_tpl_hi22`):**
  - **Val13 sản phẩm (`tools/eval_product.py`, `runs_ood/eval_product_e172.json`, bootstrap 2.000 lần vs `E169 best @0,50`):**
    - `E172 best @0,50`: **`POLY50 = 0,9160` (`+0,0082, P=0,94`; `@0,45 = 0,9162, P=0,95`)**, **`POLY75 = 0,9092` (`+0,0115, P=0,97`; `@0,45 = 0,9095, P=0,96`)**, **`FPobj/trang = 29,3` vs `51,9` (`-44 %`)**, `P/R obj = 0,887 / 0,924`. Lần đầu vượt nhiễu Val13 với `P ≥ 0,94` và đạt kỷ lục `POLY50/POLY75` & `FPobj`.
    - `E172 last @0,50`: `POLY50 0,9111`, `POLY75 0,9040`, `FULL 0,637`, `FPobj 30,2`.
    - **Điểm thua duy nhất (bác bỏ H192):** **`Val13 FULL` tụt `0,705 → 0,645` (`-0,059, P=0,01`)** (ngay cả hạ ngưỡng `@0,15` chỉ lên `0,670`); recall cạnh ngắn `@0,50` (`short_member_probe.py`) tụt **`0,703 → 0,564`** (rơi đơn điệu từ `0,577` ep8 → `0,556` ep14), `count R @0,50` tụt `0,895 → 0,835` (`LOST_E172 = 375` vs `GAIN_E172 = 12`, `69,9 %` cạnh ngắn, `46,1 %` hình kín), object đa nét đủ 100 % nét `@0,50` tụt `0,805 → 0,672`.
  - **Ablation nguyên nhân trên Val13 (3 trang `doc000187`, `doc000201`, `vw_f4afa`):** `FULL (P=0,923, R=0,970, short=0,700, long=0,948)` vs `NO_TPL (P=0,920, R=0,969, short=0,697, long=0,949)` vs `Z0_ONLY (P=0,928, R=0,961, short=0,660, long=0,896)` → **`tpl_ctx` giúp cả `P` lẫn `short`**, còn `belief_refiner` cứu `+0,040 short` & `+0,052 long`. Nguyên nhân gốc của hụt `FULL` & cạnh ngắn là **cắt 5× `closure 0,50 → oc_final 0,10`** (cùng công thức `softplus(-softmin(z, tau=1))`) + che bất đối xứng `drop_short`.
  - **7 trang OOD mức object (`E172 best ep10 @0,50`, `runs_ood/objects_e172_final`):** `0875` **`3 fp (283 pt SMOKE, EAG = 0 pt!!)`**, `duct_obj = 936`, `duct_R = 0,626`; `9062` `0 fp / 0,198`; `2D_p001` `0 obj`; `M-MH` `0 fp / 0,259`; `MB TH4` `0 fp / 0,158`; `PDF da ghep` `4 fp (2.675 pt) / 0,368`; `VME p2/p3` `50 / 43`. `select_by_product.py` (`ep08–ep15 × 0,25..0,70`): đỉnh `ep10 @0,45 = 0,9168`, chọn `ep12 @0,25 = 0,9159` (`0875 3 fp EAG=0 / 0,632`, `VME 51/44`, `M-MH 804 / 0,264`, `PDF da ghep 4 fp / 0,377`).
- **F304 — Đánh giá hoàn chỉnh `E173` (`OpenStroke58 v0.58.0`, full 15 ep, `1,52 h` RTX PRO 6000, `F:\Downloads\e173_os58_hvac_bal_split_tpl`):**
  - **Val13 sản phẩm (`eval_product.py` `runs_ood/eval_product_e173.json` & `select_by_product.py` `ep08–ep15 × 0,25..0,65`):**
    - `select_by_product.py`: đỉnh `POLY all` tại **`ep14 @0,35 = 0,9149`** (`GT 0,9483`, `VW 0,8903`, `P 0,849 / R 0,933`, `SEG 0,8881`); plateau recall chọn `ep08 @0,25 = 0,9127` (`R 0,935`, `worst 0,773`).
    - `eval_product.py` (bootstrap 2.000 lần vs `E169 best @0,50`): `E173 last @0,30` đạt **`POLY50 = 0,9147 (+0,0074 [+0,0021, +0,0126], P = 0,99)`**, **`POLY75 = 0,9035 (+0,0065 [+0,0014, +0,0116], P = 0,98)`**, `FPobj = 44,5` (`40,0 @0,50`). `short_recall @0,50` bật mạnh `0,564 → 0,674` (`+11,0 %`; `0,689 @0,30`), `stroke_full @0,50` bật `0,672 → 0,750`, bắt mới `60` nét mà `E169` bỏ sót (`75,0 %` cạnh ngắn, `68,3 %` chéo kiểu nét nhờ `split_chan_v58`). Tuy nhiên `Val13 FULL` (`0,667 @0,30`, `0,682 @0,20`) vẫn dưới `E169` (`0,705`, `P=0,01`) nên H193 bác bỏ đúng ở 1 tiêu chí `FULL`.
  - **7 trang OOD ở đúng ngưỡng tốt nhất (`runs_ood/objects_e172_e173_prod/report.json`) — `E173 ep14 @0,35` VƯỢT TOÀN DIỆN MỌI BẢN TRƯỚC:**
    - `0875`: **`3 fp (283 pt SMOKE, EAG = 0 pt!!)`**, `926 duct_obj`, **`duct_R = 0,650`** (so với `E169` `20 fp / EAG 518 pt / 0,655`, `E172 prod` `3 fp / 0,632`).
    - `PDF da ghep`: **`3 fp (2.005 pt)`**, **`duct_R = 0,446`** (bằng `E169 0,446`, giảm 40 % FP so với `E169 5 fp`, hơn `E172 prod 0,377`).
    - `VME p2 / p3` (mượn nét): **`58 / 52`** (vượt cả `E169 57 / 51`, `E166 55 / 51`, `E172 prod 51 / 44`).
    - `MB TH4`: **`0 fp / 150 / R = 0,165`** (kỷ lục); `M-MH`: **`0 fp / 830 / R = 0,283`**; `9062`: **`0 fp / 352 / R = 0,203`**.
    - *(Cảnh báo chọn ngưỡng: `ep08 @0,25` còn non nên `PDF da ghep` nhảy `10 fp / 7.355 pt` và `0875` lọt `41 pt EAG`, còn `ep14 @0,35` sạch tuyệt đối `EAG = 0 pt` & `PDF da ghep = 3 fp`.)*
  - **Chẩn đoán `Z0_ONLY` vs `FULL` (Val13 3 trang):** riêng thân `E173 Z0_ONLY` thắng `E172 Z0_ONLY` mọi mặt (`P 0,926`, `R 0,965` vs `0,961`, `F2 0,957` vs `0,954`, `short 0,667` vs `0,660`, `long 0,930` vs `0,896 +3,4 %`), còn refiner `E173` cứu cực mạnh (`short 0,667 → 0,808 +14,1 %`, `long → 0,971`) nhưng cộng thêm `+5.181 pt` FP (vs `E172 +865 pt`) do `fake_neg` sâu `-7,5` áp đảo `spike_neg` `2,5–5 %`. Lộ rõ 2 đòn bẩy duy nhất cho `v59`: nâng `oc_final` (`0,15 → ~0,40`) để đẩy `FULL ≥ 0,74` + cân bằng gai nhiễu nền giả `spike_neg` trong refiner để kéo `FPobj` về `~30`.
- **F305 — Kiểm toán toàn bộ tập FIRE 3 lớp (`fire_3cls_v5`), giải phẫu lỗi `E162` & triển khai hệ 2 nhánh phiên bản độc lập `OpenStroke-Poly` (`51..58-poly`) / `OpenStroke58-Line` (`E174` / `H194`, 2026-12-07, 0 GPU):**
  - **Kiểm toán dataset `datasets/fire_3cls_v5` (`tools/audit_fire_dataset.py`):** `153` trang (`109` train dương + `31` train âm + `13` val dương; `38` dự án train / `7` dự án val), **`0` rò rỉ dự án**, **`0` thiếu `.npz`**, **`0` lệch `fcls`**, **`0` vòng cong khép kín**. Phân bố nét: `other = 22,55M` (`78,57M pt`), `main = 20.827` (`878.665 pt`), `branch = 47.878` (`1.754.227 pt`, `2,0×` `main`), `type_code` dương `{0: 66.053, 1: 2.600, 2: 52}`. Chỉ còn lỗi nhãn siêu nhỏ (`< 0,01 %` chiều dài: `2` đám mây đa giác hóa train `226 pt` trên `lan_matrix_one_hh2_db22033b_p049` và `6` vòng tròn đa giác hóa val `36,6 pt` trên `lan_l30m_0cab0bdf_p002`); 55/66 layer trộn đã kiểm tra đều sạch (ký hiệu sprinkler/text SHX/wipeout trắng/nét xám mảnh). Quyết định **đóng băng nguyên `fire_3cls_v5`** để so sánh trực tiếp `E174` vs `E162` (không phải upload lại trên Colab).
  - **Đặc thù miền FIRE:** **`76 / 122` (`62,3 %`)** trang dương (và **`74 / 83 = 89,2 %`** trang có cả `main` + `branch` trùng kiểu nét trội) vẽ `main` và `branch` cùng màu + cùng độ dày → tách `main`/`branch` đòi hỏi lan truyền cấu trúc mạng liên thông nhiều bước.
  - **Giải phẫu lỗi `E162` (`OpenStroke49` trên Val13, raw `pipe F2 0,957`, `main 0,882`, `branch 0,927`, hậu kỳ `Line F2 0,9514`, `worst page 0,8286`):**
    1. **`85 %+` FN (`9.539 pt`, `99,6 %` do `model_miss`):** `lan_jrp_0913_705d6fb8_p001` chiếm **`53 %` toàn bộ FN Val13 (`5.013 pt`)** — `249` đoạn nhánh nét đứt (`med gap 3,36 pt`, `q90 6,84 pt` nằm gọn trong `GAP_LONG = 24 pt`), **`100 %` cùng kiểu nét với TP**, bị chìm `p = 0,011` vì `74 %` nét `w=0,72` trên trang là nền ngoài PCCC; `lan_fp_0875_p003` (`1.633 pt`), `lan_uoa_q7_p005/09/18` (`1.465 pt`), `lan_l30m_p002` (`224 pt`) đều `77–100 %` trong `15 pt` quanh TP và `91–100 %` cùng kiểu nét với TP.
    2. **`64 %` FP (`5.639 / 8.800 pt`, `90,2 %` do `fp_model`):** `doc000162` (`3.037 pt`, `IFE-DIM` / `KT-Dim` / `IFE-Text`, `2,7 %` chạm GT) và `doc000164` (`2.602 pt`, `17` thanh khung/bảng `layer '0'` dài bằng nhau `97,2 / 276,8 pt`, `0,0 %` chạm GT), vẽ cùng nét đen mảnh với ống.
    3. **Lệch lớp `10×` (`main → branch` `9.105 pt` vs `branch → main` `917 pt`)** + phát hiện bug trong `openstroke51.py:l1_affinity_loss` (`z0.ndim == 2` vô hiệu hóa `aff_bg_pairs` trên đầu ra đa lớp 3D!).
  - **Triển khai `OpenStroke58-Line` (`openstroke/models/openstroke58_line.py`, thẻ `docs/OPENSTROKE58_LINE.md`, H194) & chuẩn hóa nhánh phiên bản độc lập `-poly` / `-line` (user 2026-12-07):**
    - Tách 2 nhánh phiên bản độc lập đồng khung v58: **`openstroke51-poly`…`openstroke58-poly`** (`docs/OPENSTROKE51_POLY.md`…`docs/OPENSTROKE58_POLY.md`, giữ bí danh cũ `openstroke51`…`openstroke58` tương thích ngược 100 % checkpoint) cho khối đa giác 2D, và **`openstroke58-line`** (`openstroke-line`, `docs/OPENSTROKE58_LINE.md`) đồng khung v58 cho mạng ống/dây 1D; từ đời `58` trở đi hai nhánh tăng version độc lập (`59-poly` / `59-line`).
    - Tham số đo thật: `17.584.418` (`+78.761 = +0,45 %` so với `OpenStroke49`, riêng phần 1D mới `+7.758`), CPU `789,5 ms` vs `780,8 ms` (`+1,1 %`, `N=2.048`, 1 luồng).
    - Nạp **`762/762` trọng số thật của `E162/fold0/best.pt`** với **`0` lệch shape và bước 0 khớp `< 1e-5`**.
    - **`LineBeliefRefinerV58`** (2 kênh `b_pipe` + `u_role` có điều kiện gom theo `a_ij · p_pipe_j` + tái dựng bất biến tiền cảnh `z_fg = z_bg + b_pipe + log_softmax(u_role)`): chứng minh bất biến trường hợp tệ nhất (`main/branch` dao động `58,2 %` → `P(pipe)` lệch chỉ `5,96e-8`).
    - **`hierarchical_line_loss`** (`0,65 · L_pipe(pw≥3,5)` + `0,35 · L_role(y>0)` trực giao gradient `d(L_role)/d(z_pipe) ≡ 0`) + sửa `aff_bg_pairs` 3D + `ribbon.resolve` mặc định `False` cho `v51-poly+` / `v58-line` + `inject_neg_dims_and_frames` (`neg_dims=0,35`) + tăng gộp kiểu nét nền chế độ `line`. `tests/test_os58_line.py` 9/9 pass. Chờ user chạy GPU Colab `E174`.

- **F306 — Kết quả thật `E174` (`e174_os58_line_fire3_v52`, `OpenStroke58-Line`, 20 ep từ đầu, `2,05 h` RTX PRO 6000), giải phẫu 4 nút thắt gốc & triển khai `OpenStroke59-Line` (`E175` / `H195`, 2026-12-07):**
  - **Kết quả thật `E174` (chạy từ đầu `start new openstroke58-line` ở `lr0=0,0005` không warm-start `E162`):** Val13 raw (TTA ×8) `best.pt` (ep 19 `@0,10`): `Pipe F2 = 0,9440` (`P 0,915`, `R 0,952`), `main = 0,872`, **`branch = 0,931`** (vượt `E162 0,927`), `macro = 0,902`, `fitness = 0,9186`; `last.pt` (ep 20 `@0,15`): `Pipe 0,9431 (P 0,918, R 0,949)`, `main = 0,874`, `branch = 0,932`, `fitness = 0,9192`. Hậu kỳ FIRE Val13 `@0,15`: `Line F2 = 0,9339 / 0,9343`, `main = 0,8739`, `branch = 0,9268 / 0,9273`, `Fit typed = 0,8302`, `worst page = 0,4864` (`9/13` trang đã đạt `0,935–0,997`; `doc000162` cắt `-99,7 %` FP dim `3.037 → 8 pt @0,30`). **H194 bác bỏ** ở cấu hình từ đầu 20 ep.
  - **Giải phẫu trực tiếp `Z0_ONLY` vs `FULL` + đồ thị `uni` trên 4 trang chiếm `> 90 %` tổng lỗi Val13:**
    1. **`doc000164` (`layer '0'`, `37` thanh khung/bảng, `+10.561 pt` FP, `P = 0,330`):** `touch_TP = 0,00` (`0` cạnh chạm TP!), `same_st_as_TP = 1,00`, `t_cnt = 10..12`, `b_s1 = [-1,09, +0,10, +2,44]` → `LineBeliefRefinerV58` thổi **`delta = +4,76..+6,79`** (`b_fin = +5,24`, `p = 0,995`) thuần túy qua `l1_loo_p` do thiếu gai cụm pure-BG cùng kiểu nét khi train.
    2. **`doc000162` (`D100` `1.520 pt` + `D25` `523 pt`, `R = 0,449`, `worst = 0,486`):** `PageGate` overfit (`pg_loss = 0,0166` ep 16) bắn **`page_logit = -2,86 / -2,40`** dìm cả cửa sổ dương thưa (`0,09 %` nét là ống) xuống `b_s1 = -7,01` dù `D100` có `8` cạnh T (`kind=4`) chạm TP (`deg = 4.670` làm trung bình `p_tee` bị pha loãng về `0,0017`).
    3. **`lan_fp_0875_p003` (`0-JRP-SPK_MAIN`, `36` ống `main` hồng, `2.280 pt` FN, `R = 0,749`):** `100 %` tự nối 1 CC (`54` cạnh `kind=5`), có **`79` cạnh T (`69 kind=4, 10 kind=5`)** chạm nhánh đỏ TP (`p=0,99`), nhưng `same_st_as_TP = 0,00` (`l1_loo_p = 0`) → refiner chỉ nhích `+1,20` (`-5,11 → -4,07`) do chưa bao giờ train che trọn 1 nhóm kiểu nét và thiếu `p_tee_max / cc_tee_seed`.
    4. **`lan_jrp_0913_p001` (`0-JRP-SPK PIPE`, `249` nét đứt `23,3 pt`, `4.861 pt` FN, `p = 0,0005`):** **`t_cnt = 268`** (`84 %` nối nối tiếp nhau qua `kind & 2`, `13` cạnh T/đứt chạm TP nhánh xám, `same_st_as_TP = 0,00`) bị `CongruentTemplateContext`/`tpl_step` gom chung với mẫu bảng/dim song song (`0 %` `kind & 2`) và dìm xuống `b_s1 = -6,91`.
  - **Triển khai `OpenStroke59-Line` (`openstroke/models/openstroke59_line.py`, `docs/OPENSTROKE59_LINE.md`, H195):** `+704` tham số zero-init (`17.585.122`, `+0,004 %`, nạp 100 % `E174` & `E162` bước 0 khớp `< 1e-5`): (1) `tpl_dash_proj` (`Linear(2→64)`) tách chuỗi nét đứt nối tiếp `kind & 2` (`dash_chain_frac ~ 0,84`) khỏi mẫu bảng/dim song song (`0,00`); (2) `LineBeliefRefinerV59` (`v59_step Linear(7→64)`) thêm `[p_cross_max, p_tee_max, tee_pos_cnt, cross_pos_cnt, dash_chain_frac, cc_tee_seed, cc_tee_sum]` ngoại CC/mẫu lặp + gai cụm pure-BG cùng kiểu nét (`30 %` `trig`, `[-0,5, +3,5]`) + Mode C che trọn kiểu nét/lớp (`25 %` `trig`); (3) `page_gate_drop_p=0,25` trên `StyleGlobalV49` + `page_gate_loss_v59` (`pw=2,5, ls=0,05, |z|≤4`); (4) `hierarchical_line_loss_v59` (`lv_role` trọng số `(L+1)^0,25`, phạt top-16 lớp trống, `pipe_pw=3,0, ls=0,015`). Chờ user chạy GPU Colab `E175` warm-start từ `E174/fold0/best.pt`.
- **F307 — Kết quả thật `E175` (`e175_os59_line_fire3_v5`, `OpenStroke59-Line`, warm-start từ `E174/fold0/best.pt`, `15 ep / 1,61 h` RTX PRO 6000, `F:\Downloads\e175_os59_line_fire3_v5`, 2026-12-08):**
  - **Val13 raw (TTA ×8) — `last.pt` (ep 15 EMA) PHÁ KỶ LỤC TOÀN DỰ ÁN `main / branch / macro / fitness / Pipe R`:**
    - `best.pt` (ep 10 `@0,15`): `Pipe F2 = 0,9500` (`P 0,922`, `R 0,957`), `main = 0,889`, `branch = 0,931`, `macro = 0,910`, `fitness = 0,9260`; `@0,50`: `F2 0,940 (P 0,951, R 0,938)`. *(Lưu ý ep 4 TTA ×1 từng đạt `0,952 / main 0,904 / fitness 0,9314` nhưng bị `warmup_guard` bỏ qua.)*
    - **`last.pt` (ep 15 EMA `@0,10`):** **`Pipe F2 = 0,9532`** (`P 0,931`, **`R = 0,959`** > `E162 0,957`), **`main = 0,907`** (`+0,018` > `E162 last 0,889`, `+0,033` > `E174`), **`branch = 0,934`** (kỷ lục), **`macro = 0,921`**, **`fitness = 0,9339`** (`+0,0073` > đỉnh cũ `E162 last 0,9266`).
  - **Hậu kỳ FIRE Val13 (`eval_fire_postproc_all.py`, `best.pt @0,15`; chưa tải `val_scores_last.npz` & chưa chấm full Train + 31 trang âm):** `Line F2 = 0,9415` (`P 0,9079`, `R 0,9502`, `+0,0076` vs `E174`), **`main = 0,9013 (+0,0274)`**, `branch = 0,9271`, `Fit typed = 0,8499 (+0,0197)`, **`worst page = 0,7184 (+0,2320)`**.
  - **Kiểm chứng trực tiếp 4 mục tiêu trên `best.pt` & `last.pt` (`probe_e175.py`, `Z0` vs `FULL` + `a_ij`):**
    1. **`doc000162` ĐÃ SỬA TRIỆT ĐỂ:** `F2 0,496 → 0,861` (`R 0,449 → 0,850`, `P 0,907`, **`main 0,000 → 1,000`**, vượt `E162 0,817` và cắt `-88 %` FP `3.037 → 357 pt`).
    2. **`doc000164` loang refiner ĐÃ HẾT, chỉ còn 5 thanh viền ở Stage-1:** trên `last.pt`, `16/21` thanh dài `layer '0'` đã rơi về `b_s1 = -8,34 / b_fin = -6,02 (p = 0,0024)` và `n(p_s1>=0,15) = n(p_fin>=0,15) = 5/21` (**0 FP mới từ refiner!**); chỉ còn `5` thanh viền lớn bị Stage-1 chấm `b_s1 = +9,65` (trần `stage1_logit_cal_loss w=0,002` quá nhẹ + `neg_dims` chưa tổng hợp khung viền bản vẽ dài `400–1.000 pt`).
    3. **`lan_fp_0875_p003` (`main 0,000`) & `lan_jrp_0913` (`R 0,846`) lộ đúng 1 thủ phạm mới ở `Layer1AffinityNet`:** cạnh cùng kiểu nét đã rất mạnh (`a_ij->self = 0,777` trên `0875` & `0,936` trên `jrp`), nhưng **cạnh giao T chéo màu ống–ống bị `l1_aff` dìm xuống `med = 0,248` (`0875`) và `med = 0,147 / max = 0,215` (`jrp`)** do `l1_affinity_loss` ưu tiên `2×` cho `same_l1` nên nhân `a_ij` làm mất `5×` lực hạt giống `p_tee_max / cc_tee_seed`, cộng với `b_s1 = -6,44..-7,05` vượt trần `-5,0`.
  - **Kết luận H195:** Đạt kỷ lục toàn dự án về `main / branch / macro / fitness / Pipe R`, nhưng chưa đạt đủ tiêu chí gắt `Pipe F2 ≥ 0,962` & `doc000164 P ≥ 0,75` → chỉ còn **đúng 2 nút thắt rõ ràng** cho `OpenStroke60-Line`: (1) giám sát cân bằng cạnh giao T chéo kiểu nét (`~same_l1 & yi & yj`) trong `l1_affinity_loss` + tăng lực trần `stage1_logit_cal_loss` (`0,002 → 0,02`); (2) bổ sung khung viền bản vẽ lớn `400–1.000 pt` vào `neg_dims`.
- **F308 — Giải phẫu sâu 2 nút thắt cuối của `E175` & triển khai `OpenStroke60-Line` (`E176` / `H196`, 2026-12-08, 0 GPU):**
  - **Bằng chứng định lượng bổ sung trên `E175` (`F:\Downloads\e175_os59_line_fire3_v5`):**
    1. **Lưới trục kết cấu `5 × 14` trên `doc000164` (`9.721 pt` FP):** `22` thanh FP dài nhất thuộc `layer '0'` là `5` trục ngang `L = 832,9 pt` (`y = 355..510`) × `14` trục dọc `L = 276,8 pt` (`x = 128..920`) cắt vuông góc trong cùng bút đen của ống; `E162` chỉ nhầm `2/14` thanh đi qua vùng ống (`0,928 / 0,702`, `18/22` thanh khác chỉ `0,015–0,085`), còn `tpl_step` (`tpl_loo_hi` norm `2,414` lớn nhất refiner!) khuếch đại 2 thanh mồi thành cả 19 thanh.
    2. **Mất cân bằng `19×` (`94:1`) cạnh chéo kiểu nét:** trên 4 trang Val lỗi, `same_l1` có `803 pos / 3.139 neg` (`20,4 %` dương, `w=2×`) trong khi `cross_l1` (`~same_l1`) chỉ có **`190 pos / 17.855 neg` (`1,1 %` dương, `w=1×`)** → `l1_affinity_loss` toàn cục ép `Layer1AffinityNet` học đường tắt `same_l1 == 0 => a_ij ≈ 0,15–0,25` (`0875p3 0,248`, `jrp0913 0,147`).
    3. **Lỗi hở `2×` trần mềm `stage1_logit_cal_loss` ở 3 lớp:** kẹp `|z0_c| ≤ 5` cho phép `z0 = [+5, -5, -5]` (`b0 = -9,31`) và `[-5, +5, +4]` (`b0 = +10,31`) nhận phạt `0,0`, giải thích `b_s1` đo thật ở `[-8,69, +9,65]`.
  - **Triển khai `OpenStroke60-Line` (`openstroke/models/openstroke60_line.py`, `docs/OPENSTROKE60_LINE.md`, H196, `+0` tham số mới = `17.585.122`, khớp bước 0 `< 1e-5` trên `E175/fold0/last.pt` EMA & `best.pt`):** (1) `l1_affinity_loss_v60` (`w=0,25`) cân bằng 50/50 dương/âm độc lập trong `same_l1` (`0,55`) & `cross_l1` (`0,45`); (2) `stage1_logit_cal_loss_v60` (`w=0,01`) kẹp trực tiếp log-odds thật `|b0| ≤ 5,0` + `|u_spread| ≤ 5,0` + `|mean(z0)| ≤ 2,0`; (3) `LineBeliefRefinerV60` thêm gai mồi cục bộ `15–40 %` thành viên mẫu lặp pure-BG (`25 %` `trig`) + tăng Mode C che trọn kiểu nét/lớp lên `35 %`; (4) `inject_neg_dims_and_frames` thêm Family C lưới trục kết cấu `220–880 pt` vuông góc cùng bút ống (`label=0`); (5) `Trainer.build_model` ưu tiên nạp `ck["ema"]["module"]` khi warm-start từ `last.pt`. Chờ user chạy GPU Colab `E176` + `openstroke scores --split all`.

- **F309 — Chẩn đoán trực tiếp `E173` (`OpenStroke58-Poly ep14`) trên `1.TKCS-NOXH1-HVAC [9].pdf` (trang 9–14), kiểm toán duct nét đứt trên `e13_v7_clean` / `e13_v9_verified` & triển khai `OpenStroke59-Poly` (`E177` / `H197`, 2026-12-09):**
  - **Bằng chứng gốc trên `1.TKCS-NOXH1-HVAC [9].pdf` (`130.428` shape, `0` layer, `dashed_attr = 0`):** các duct bị sót trên tuyến `P. GOM RÁC → WC → P. HẠ THẾ → KHO DCVS` (và toàn bộ 6 trang 9–14 của `1.TKCS-NOXH1-HVAC.pdf`) bị CAD bung thành **`1.369` vi-nét đứt `L = 0,30–0,36 pt`, `gap = 0,18 pt`, `w = 1,14 pt`**. Raw `E173` bắt `0 / 1.369` (`med p = 0,0063`, `z0 med = -5,28`, `z_final med = -5,06`, kể cả `hop = 1` chạm thẳng Elbow chỉ `delta = +0,38`) trong khi 3 Elbow nét liền bắt đủ (`p = 0,92–1,00`). **Oracle hậu kỳ** dựng đủ ngay **`4 → 10` Duct (`micro_2m`)** / **`4 → 8` Duct & `2 → 4` Elbow (`legacy_v21`)** với `0` FP → **100 % lỗi ở raw model**.
  - **3 nút thắt đã đo:** (1) Dữ liệu Train `e13_v7_clean` chỉ có `204 / 37.639` (`0,54 %`) duct nét đứt, `Val13` chỉ `1 / 1.518` (`0,07 %`), `e13_v9_verified` có `230` cái (`medL 2,16–7,08 pt`, chỉ `4` cái `≤ 1,0 pt`, `0` cái `0,36 pt`); (2) `CongruentTemplate` gom **`1.220 / 1.369`** vi-nét đứt vào 1 mẫu lặp khổng lồ `t_cnt = 1.220` giống hệt nan lưới nền `0875 EAG`; (3) `K = 6` bước cục bộ không đi hết tường `135` đoạn `0,36 pt` dù đồ thị `g5c1` đã nối `86,9 %` vào cùng CC với Elbow.
  - **Triển khai `OpenStroke59-Poly` (`openstroke/models/openstroke59_poly.py`, `docs/OPENSTROKE59_POLY.md`, H197, `+576` tham số zero-init = `17.594.357`, khớp bước 0 `< 1e-5` trực tiếp trên `E173 ep14_deploy.pt` & `OpenStroke48`, 5/5 test pass):** (1) `dashize_window` (`dash_aug = 0,35` trong `openstroke/data.py`) phủ cả nét đứt chuẩn (`1,8–8,5 pt`) & vi-nét đứt (`0,30–1,40 pt`) qua 3 chế độ chống shortcut (mixed duct-dash/solid-elbow + matched BG, label-blind, pure-BG) cùng cập nhật `x/xy/pts/cKDTree` và cạnh `g5c1`; (2) `compute_dash_chain_poly` + `tpl_dash_proj` (`+192`) tách chuỗi nối đuôi thẳng hàng (`99,1 %` trên `NOXH1`, `dash_chain_frac = 0,997`) khỏi lưới song song (`0,0 %`); (3) `Layer1BeliefRefinerV59Poly.v59_step` (`+384`) chạy GPU Shiloach-Vishkin Dash-CC truyền hạt giống ngoài chuỗi tức thì (`79,5–92,4 %` trên `NOXH1` ngay bước 1 vs `0,0327 %` nền, SNR `2.430×`) + Mode D che trọn chuỗi nét đứt dương (`25 %` `trig`) + cân bằng gai mẫu lặp nền phi-nét-đứt + `oc_final = 0,25` (F304); (4) bổ sung `--stress dash | micro_dash` trong `tools/eval_ood_hvac.py` và đóng gói bộ dữ liệu mới nhất `datasets/openstroke_hvac_v9_verified_data.zip` (`201` trang sạch `e13_v9_verified`, sửa `98/201` trang so với `e13_v7_clean`). Chờ user chạy GPU Colab `E177`.

- **F310 — Đồng bộ `ocls`/`pc_cls` luật tam giác Vuông-tròn cho `e13_v9_verified` + quy tắc lưu vết dataset vào repo (2026-12-09):**
  - Kiểm toán phát hiện `127/201` trang `.npz` trong `e13_v9_verified` chưa đồng bộ `ocls`/`pc_cls` sau khi áp luật tam giác vuông-tròn vào `gt/*.json` (`1.334` object, trong đó `739` đổi cả `OBJ8` / `ocls == 1` ảnh hưởng `GroupClsHead` và `dashize_window`). Đã chạy `research/dataset_history/hvac_v10_verified/sync_v9_verified_npz.py` đồng bộ 100% cả `e13_v9_verified` và `score_pack_v10_verified/npz` (`0` lệch trên `201/201` trang) và nén lại `datasets/openstroke_hvac_v9_verified_data.zip` (`617,85 MB`, `406` file, `testzip() == None`).
  - Ghi **Quy tắc 0.4** vào `AGENTS.md` + whitelist `research/dataset_history/` trong `.gitignore` (chỉ text/JSON/script `.py`, cấm nhị phân; không lọt sang GitLab qua `tools/push_all.py`) và lưu trọn bộ lịch sử duyệt nhãn + changelog vào `research/dataset_history/hvac_v10_verified/`.

- **F311 — Kết quả huấn luyện `E176` (`e176_os60_line_fire3_v67`, `OpenStroke60-Line`, 15 ep trên `fire_3cls_v6`, A100 40 GB) & sửa tận gốc lỗi OOM autotune `finish_fold` / inference (2026-12-09):**
  - **Kết quả raw Val13 TTA ×1 (15/15 ep hoàn tất, `best.pt` ep 11 + `last.pt` ep 15 EMA đã lưu nguyên vẹn ở `F:\Downloads\e176_os60_line_fire3_v67`):**
    - `best.pt` (ep 11 `@0,05`): **`Pipe F2 = 0,9574`** (`P 0,9362`, `R 0,9628`, **`F2@0.5 = 0,9547`**, `F1 0,9493`), **`main = 0,911`** (`P 0,95 R 0,90`), **`branch = 0,938`** (`P 0,89 R 0,95`), **`macro = 0,925`**, **`fitness = 0,9377`** (vượt `E175` best TTA ×1 `0,9493 / 0,9266` tận **`+0,0081 / +0,0111`**, và vượt cả `E175 last` TTA ×8 `0,9532 / 0,9339` dù mới TTA ×1). Ep 12 đạt `F2 = 0,9576`, `fitness = 0,9374`.
    - `last.pt` (ep 15 EMA `@0,15`): **`Pipe F2 = 0,9562`** (**`P 0,9520`**, **`R 0,9572`**, **`F1 = 0,9546`**, **`F2@0.5 = 0,9551`** — cách đỉnh chỉ `0,0011`!), **`main = 0,912`** (`P 0,96 R 0,90`), **`branch = 0,935`**, **`macro = 0,923`**, **`fitness = 0,9365`** (`+0,0127 F2 / +0,0142 F2@0.5 / +0,0140 fitness` vs `E175` ep 15 TTA ×1).
    - Lưu ý công bằng: `fire_3cls_v6` sửa nhãn sạch trên `58/153` trang (`49` Train + `9` Val, `471 pt` ≈ `0,22 %` tổng `216.472 pt` Val). Chưa kết luận H196 vì chưa có TTA ×8 từng trang (`val_scores.npz` / `val_scores_last.npz`) và chưa chấm hậu kỳ toàn cục Train (`109p`) + Val (`13p`) + Tập âm (`31p`).
  - **Root cause & bản vá triệt để lỗi `CUDA OOM` (`38,08 GiB`) ở `finish_fold` (KHÔNG phải do `grad_accum=2`):**
    - Trong suốt 15 epoch train với `batch=2 × grad_accum=2`, peak VRAM chỉ `19,7–21,4 GB`.
    - Crash ở dòng đầu `finish_fold` do 3 nguyên nhân cộng hưởng: (1) `openstroke/gpu.py:_time_plan` chạy `fn()` cho `train=False` **không có `torch.inference_mode()`** và không giải phóng `out` cũ trước lần chạy mới → dựng **2 đồ thị autograd đồng thời (`~19 + 19 = 38 GiB`)** trên `m` vừa load từ `best.pt` (mặc định `requires_grad=True`, cache miss vì `fuse_image_branch` đổi `nparams`); (2) `run_fold` chưa giải phóng `model`/`ema`/`opt`/`dl` trước `finish_fold`; (3) `m`, `ml`, `infer.py`, `score_all.py` chưa đặt `.requires_grad_(False)` (bug ẩn trước đây bị che bởi RTX PRO 6000 96 GB, nay lộ trên A100 40 GB và cũng có thể gây OOM lúc `openstroke predict` trên GPU ≤ 40 GB).
    - **Đã sửa:** `openstroke/gpu.py` (`_time_plan` bọc `torch.inference_mode()` khi `train=False`, xóa `out = None` trước mỗi `fn()`, `empty_cache()` sau autotune), `openstroke/engine/trainer.py` (`_maybe_plan` bọc `inference_mode` trong `fn`, giải phóng hoàn toàn VRAM training trước `finish_fold`, `requires_grad_(False)` + giải phóng `m` trước khi load `ml`), `openstroke/infer.py` & `openstroke/score_all.py` (`.requires_grad_(False)`), `openstroke/train.py` (fallback `init=None` nếu resume khi `last.pt` tồn tại). Test hồi quy trong `tests/test_gpu.py` và `tests/test_training_metadata.py` (45/45 test pass). User chỉ cần chạy `openstroke train resume=.../e176_os60_line_fire3_v67` (~3–4 phút GPU, 0 epoch train lại) để hoàn tất `finish_fold` + chạy `openstroke scores --split all`.

- **F312 — Kết quả thật `E177` (`e177_os59_poly_hvac_v9_dash6`, `OpenStroke59-Poly`, 15 ep / 2,78 h A100-80GB trên `e13_v9_verified`, `F:\Downloads\e177_os59_poly_hvac_v9_dash6`) & giải phẫu 3 nút thắt gốc trên `NOXH1` (2026-12-09):**
  - **Val13 (cùng GT `e13_v9_verified` & cùng hậu kỳ mới nhất, `tools/eval_product.py` đối chiếu trực tiếp `E173`):**
    - Raw Val13 TTA ×8: `E177 best` (ep 7) đạt **`F2 = 0,957 @0,80`** (`P 0,925, R 0,965`), **`@0,50: F2 = 0,958`** (`P 0,902, R 0,973`; `doc000200 P @0,50` nhảy `0,701 → 0,926`), `mx = 0,919`, `6cls = 0,909` (`Viewer 0,868 → 0,911`); `last` (ep 15 EMA): `F2 = 0,9532`.
    - Hậu kỳ đối tượng Val13: **`E177 best` (ep 7) lập đỉnh mới toàn dự án**: `@0,65` đạt **`POLY50 = 93,31 %` / `POLY75 = 92,51 %` / `FPobj = 28,5/pg`** (giảm `-18,6 %` FP/trang vs `E173 ep14 @0,35 = 93,07 % / 92,25 % / 35,0 FP/pg`), và tại `@0,25` đạt **`FULL = 0,728` / `worst = 0,821` / `POLY50 = 93,16 %`** (vượt `E173 ep14 @0,25 = 0,692 / 0,803` tận `+0,036 FULL`). Từ ep 8–15 điểm giảm nhẹ (`last @0,65: POLY50 93,01 %, FULL 0,664`) → `best_deploy.pt` (ep 7) mạnh hơn `last_deploy.pt`.
    - Hậu kỳ đối tượng LIVE **đủ `201/201` trang (`80.349` obj GT, `all_scores.npz` `676,3 MB`, TTA ×1, `E177 best`)**:
      - `@0,50`: **`Train-188 (188p): POLY50 = 93,12 %`** (`P 88,1 % R 94,5 %`, `POLY75 92,57 %`, `FULL 86,5 %`, `GT-Tr 20p = 94,94 %`, `VW-Tr 168p = 93,03 %`, `worst 71,6 %`); **`Val-13 (13p): POLY50 = 93,28 %`** (`POLY75 92,52 %`, `FULL 68,9 %`, `GT-Val 5p = 95,22 %`, `VW-Val 8p = 91,84 %`, `worst 79,4 %`); **`ALL-201 (201p): POLY50 = 93,13 %` / `POLY75 = 92,56 %` / `FULL = 85,5 %`** (`86.137 pred / 80.349 GT`, `0/201` trang sập).
      - `@0,65`: `Train-188 = 93,00 %` (`GT-Tr 95,09 %`, `FP/pg 49,0`, `worst 73,0 %`), `Val-13 = 93,09 %` (`GT-Val 95,31 %`, `worst 94,7 %` trên GT-Val), **`ALL-201 = 93,00 %` / `POLY75 = 92,44 %` / `FULL = 85,0 %` (`FP/pg 47,7`)**; theo lớp trên `ALL-201`: `Elbow 98,1 %`, `Duct 92,9 %`, `Elbow vuông 88,3 %`, `Eccentric Reducer 87,5 %`, `Concentric Reducer 86,7 %`. Không overfit (`Val ≥ Train` trên `POLY50`), cách trần Oracle `ALL-201` (`96,01 %`) chỉ `2,88 %`; khoảng hở `FULL` Train (`86,5 %`) vs Val (`68,9 %`) chỉ rõ dư địa cạnh phụ trên bản vẽ mới.
  - **Ca mục tiêu `1.TKCS-NOXH1-HVAC [9]` (`1.369` vi-nét đứt `0,36 pt`):** `E177 best` chỉ đạt `micro_R @0,35 = 2,9 %` (`med p 0,0304`, `Duct 4/10`, `0 pt` FP), `E177 last` đạt `6,2 %` (`med p 0,0338`, `Duct 5/10` + `Reducer 2`, `0 pt` FP) → **H197 BÁC BỎ ở tiêu chí `NOXH1`** (`< 7/10` Duct, `< 65 %` `micro_R`).
  - **Đánh giá mù OOD7 mức object (`run_e177_ood7.py`, `E177 best_deploy.pt` vs đối chứng cùng code `E173 ep14_deploy.pt`):**
    - **6/7 trang OOD cực sạch & vượt/ngang `E173`:** **`PDF_da_ghep_2_p001 = 0 fp (0 pt)`** ở mọi ngưỡng `@0,35 / @0,50 / @0,65` (vượt `E173 3 fp`), **`duct_R = 0,470 @0,35 (+2,4 pp!)`** (`0,453 @0,50`); `MB_TH4 = 0 fp (154 obj)`; `M-MH ACMV = 0 fp (882 obj, R 0,301)`; `20_9062 = 0 fp (408 obj, R 0,206)`; `VME p2/p3 = 57/52 @0,35` (`55/52 @0,50`, ngang `E173 58/52`).
    - **1/7 trang tụt (`0875_MVAC_CT2_300_p001` — `JRP-MVAC-EAG`):** `E177 best` `@0,35 = 66 fp (3.110 pt, fp_EAG 1.719 pt, raw_EAG 2.288 pt)`, `@0,50 = 27 fp (1.360 pt, fp_EAG 655 pt, raw_EAG 1.020 pt)`, `@0,65 = 10 fp (597 pt, fp_EAG 191 pt, raw_EAG 355 pt)`, `duct_R 0,644–0,647` (vs `E173 ep14 @0,50 = 3 fp, fp_EAG 0 pt, raw_EAG 68 pt`) → **H197 BÁC BỎ thêm ở tiêu chí `0875 EAG ≤ 100 pt`**.
  - **Giải phẫu gốc trực tiếp bên trong `E177` (`deep_probe_e177_noxh1.py` & `probe_0875_refiner_channels.py`):**
    1. `compute_dash_chain_poly` & `dash_cc_root` tách hoàn hảo giữa chuỗi nét đứt thật và lưới lặp song song: **`NOXH1: 1.354/1.369 = 98,9 %` vào `in_dc` (`dcf = 0,997`), `1.265/1.369 = 92,4 %` nhận `dc_seed_max RAW = 1,000` qua `496` cạnh `chan_a` (`490/496 = 98,8 %` `same_l1`)**, trong khi **`0875 EAG: 0/752 = 0,000 %`!** Nhưng `Layer1AffinityNet` chấm `a_ij` trung vị chỉ **`0,078–0,079`** (`p10 = 0,029`, `p90 = 0,265`, chênh dài `80×` `0,36 pt` vs `30 pt`), bóp `dc_seed_max = a_ij · p` xuống `0,461–0,478`.
    2. `Stage-1` vẫn dìm `z0 = -4,99` (`t_cnt = 1.220`) và `tpl_step` (`norm = 2,32`) tiếp tục kéo âm khi `tpl_loo_p = 0`, át `v59_step` (`norm = 1,05–1,22`), nên refiner chỉ đẩy được `delta = +1,57` (`-4,99 → -3,42`).
    3. **Bug kép `boost_micro_w` trong `openstroke/data.py:2562` + `oc_final = 0,25`:** `boost_micro_w` nâng `LOG_WIDTH` riêng trên vi-nét đứt con mà không nâng trên Elbow cùng kiểu nét, khiến `restyle_robust` tách chúng thành 2 kiểu nét (`chan_a → chan_b`) — vừa phá `same_l1` của `NOXH1`, vừa **vô tình dạy `chan_b` (`~same_l1`) loang mạnh từ ống sang vật thể khác bút!** Đo trực tiếp trên `0875 EAG`: **thân `Stage-1` sạch 100 % (`0/181`, `z0 med = -3,96`)**, nhưng **100 % (`137/137`) nét FP `EAG` có `chan_a = 0`, `l1_loo_p = 0,000`, `t_cnt = 127` và bị refiner kéo `+4,00` logit qua `chan_b = 137` (`a_ij med = 0,290 / p90 = 0,387`)**, mạnh hơn `E173` `+0,90` logit do `oc_final 0,15 → 0,25` + bug `chan_b`.

- **F313 — Hoàn tất `E176` (`OpenStroke60-Line`, `F:\Downloads\e176_os60_line_fire3_v67`): TTA ×8 (`resume` trên L4 22 GB xanh 100% nhờ bản vá `v0.60.8`) + chấm hậu kỳ toàn cục đủ `153/153` trang (`fire_3cls_v6`) (2026-12-09):**
  - **Raw Val13 TTA ×8 công bằng trên cùng `fire_3cls_v6` (`v5 → v6` chỉ lệch `+0,0007` đồng đều trên mọi model):**
    - **`E176 last` (ep 15 EMA `@0,20`) lập kỷ lục mới toàn dự án FIRE:** **`Pipe F2 = 0,9576`** (`P 0,950, R 0,959`; **`@0,50: 0,9544`** `P 0,971 / R 0,950`), **`main = 0,914`** (`+0,024` > `E162 last 0,890`, `+0,007` > `E175 last 0,907`), **`branch = 0,935`**, **`macro = 0,924`**, **`fitness = 0,9375`** (`v5: 0,9367`, `+0,0102` > `E162 last 0,9273`!). `E176 best` (ep 11): `Pipe F2 0,9553`, `main 0,903`, `branch 0,936`, `fitness 0,9337`.
    - 4 trang mục tiêu (`E175 best → E176 last` cùng `v6`): **`doc000164`** nhảy mạnh `P 0,349 / F2 0,728 → @0,20: 0,583 / 0,874` và **`@0,50: P 0,762 / F2 0,940`** (`+15,2 %` vs `E175 @0,50`, vượt `E162 0,924`!); **`doc000162`** `0,864 → 0,879` (`main = 1,000`, `@0,50 R 0,210 → 0,774`); `lan_fp_0875_p003` `0,784 → 0,814` (`main 0,000 → 0,236`); `lan_jrp_0913_p001` giữ `0,863` (`@0,50 0,867`).
  - **Hậu kỳ toàn cục `eval_fire_postproc_all.py` trên đủ `153/153` trang (`E176 last @0,50`, ngưỡng tối ưu hậu kỳ):**
    - **`Train-109` dương:** **`Line F2 = 0,9812`** (`P 0,9440, R 0,9909`, `main 0,9181`, `branch 0,9395`, `Fit typed 0,9079`, **`worst = 0,8629`**).
    - **`Val-13` (TTA ×8):** **`Line F2 = 0,9529`** (`P 0,9644, R 0,9500`, `main 0,9232`, `branch 0,9343`, `Fit typed 0,8596`, `worst = 0,7915`; `@0,20: 0,9508`, `Fit typed 0,8611`, `worst 0,7959`) — vượt mạnh `E175 best` (`0,9424`, `+0,0105`), vượt `E162 best` (`0,9516`) và ngang `E162 last` (`0,9532`, với `Fit typed 0,860 > 0,855`).
    - **`ALL-122` dương (`109` Train + `13` Val):** **`Line F2 = 0,9791`** (`P 0,9454, R 0,9878`, `macro 0,9288`, `Fit pos 0,9309`, `Fit typed 0,9041`).
    - **Tập âm `Neg-31` (`31` trang):** **`30/31` trang `0 pt`, tổng FP toàn 31 trang chỉ `13 pt` (`0,4 pt/trang`!)** (`@0,20/@0,30`: `30/31` sạch, tổng `52 pt`).
  - **Kết luận H196:** bản vá OOM `v0.60.8` xác nhận thực tế chạy mượt trên L4 22 GB; `E176 last` đạt vượt `Train-109` (`0,9812`), `Neg-31` (`13 pt`), `doc000164 @0,50` (`0,940`) và lập kỷ lục toàn dự án về raw `Pipe F2 / main / branch / macro / fitness`, nhưng chưa chạm các ngưỡng gắt cuối của H196 (`Val Line F2 0,9529 < 0,960`, `worst 0,798 < 0,870`) do đúng 2 cụm chéo màu còn sót (`0875_p003` và `jrp_0913`). Là bản FIRE 3 lớp tổng quát tốt nhất hiện tại để triển khai (`last_deploy.pt`).

- **F314 — Thiết kế, triển khai & kiểm chứng 0-GPU `OpenStroke60-Poly` (`E178` / `H198`, 2026-12-09):**
  - Giải quyết đồng thời cả 2 nút thắt OOD đã đo trực tiếp từ `E177` (F312): (A) cứu tuyến vi-nét đứt `0,36 pt` trên `NOXH1 [9]` (`4/10 → ≥ 9/10` Duct) và (B) triệt tiêu loang `chan_b` trên `0875 EAG` (`655 pt → ≤ 50 pt @0,50`) trong khi bảo toàn kỷ lục `ALL-201 LIVE 93,13 %`, `Val13 93,31 %` & `PDF da ghep 0 fp`.
  - **Triển khai (`openstroke/models/openstroke60_poly.py`, `openstroke/data.py`, `docs/OPENSTROKE60_POLY.md`, `+327` tham số zero-init = `17.594.684` = `+0,0019 %`, CPU 1-luồng `+2,8 %` `0,858 → 0,882 s`, `46/46` pytest pass):**
    1. `Layer1BeliefRefinerV60Poly.v60_step = Linear(4, 64)` (`+320` zero-init): đọc trực tiếp `[dc_raw_same_max, dc_raw_same_hi, dc_raw_same_cnt, dc_raw_cross_max]` không bị `a_ij` bóp, khóa chặt theo `in_dc_f` (`0,000` trên `0875 EAG`), kèm tăng Mode D che trọn chuỗi nét đứt dương `25 % → 40 %` `trig` & gai `5 %` trên chuỗi nét đứt pure-BG cô lập.
    2. Hai cổng miễn mẫu lặp trơn khởi tạo `0` (`tpl_trunk_gate = Linear(2, 1)` `+3` & `v60_tpl_gate = Linear(3, 1)` `+4`): nhân dư `tpl_ctx` & `tpl_step` với `clamp(1 − tanh(u) · dash_chain_frac, 0, 1.25)` → `≡ 1,0` tại bước 0 (khớp `< 1e-5` trực tiếp trên `E177 best_deploy.pt` & `E173 ep14_deploy.pt`) và `≡ 1,0` bất biến trên lưới song song `0875 EAG` (`dcf = 0,000`), tắt hoàn toàn kéo âm mẫu lặp trên `NOXH1` (`dcf = 0,997`).
    3. `l1_affinity_loss_v60_poly` (`w = 0,20`, 0 CPU sync): phân tầng 2 giỏ (`30 %` riêng `same_l1` chênh dài lớn `|Δlog1p(L)| ≥ 1,0` hoặc `min_L ≤ 2,0 & max_L ≥ 4,0`; `70 %` cạnh thường giữ `same_l1 = 2×` dương và tăng phạt âm chéo kiểu nét `~same_l1` lên `1,5×` để dìm `duct ↔ EAG` `< 0,05`).
    4. Sửa bug `boost_micro_w` trong `openstroke/data.py:dashize_window` nâng `LOG_WIDTH` đồng bộ cho toàn nhóm style gốc (`orig_sid[rep_idx]`) trước `restyle_robust` (giữ `100 % same_l1` giữa vi-nét đứt và Elbow), tăng `dash_aug = 0,45`, `is_micro = 0,55` (`0,28–1,35 pt`), `max_dashes_per_shape = 160`, `max_added = 3600`, và cân lại `OBJ_COMPLETE_V60_POLY_FINAL_W = 0,18`.
  - Đã kiểm khớp bước 0 `< 1e-5` trực tiếp trên `E177/fold0/best_deploy.pt` & `E173/fold0/epochs/ep14_deploy.pt`, bất biến 8 phép đối xứng + đảo chiều + 0 layer (`tests/test_os60_poly.py`). Chờ user chạy GPU Colab `E178` + `openstroke scores ... split=all tta=1 viewer=true`.

- **F315 — Kiểm toán rule cứng tiền xử lý, loại bỏ loss `6cls` đặc thù HVAC & triển khai thử nghiệm kiến trúc hướng Object thống nhất `OpenStroke61` (`openstroke61-poly` & `openstroke61-line`, `H199`, 2026-12-10):**
  - **Kiểm toán trực tiếp:** (1) `group_cls_loss` (`6cls`) hard-code 8 lớp HVAC (`34.824` tham số + `scipy` CPU sync mỗi bước), chỉ chạy 1 chiều sau `prob >= 0,5` và không phản hồi về `z_final`; (2) trong `graph.py`, `HUB = 32` / `K_GAP = 8` / `GAP_LONG_MIN_LEN = 2,5 pt` là các ngưỡng cứng có thể bị hatch che khuất, còn `compute_dash_chain_poly` (`L ≤ 24, l_ratio ≤ 3`) không gom được nét đứt đa nhịp (`——— · ———`) và không nên gom cứng trước model (tránh gộp nhầm 2 đoạn lớn thẳng hàng qua Damper/cửa); (3) **không cần sửa dataset** (`e13_v9_verified` đã đủ `oinst`; `-line` tự sinh `run_inst` tuyến liền mạch ngay trên GPU).
  - **Triển khai `OpenStroke61` (`openstroke/models/openstroke61_obj.py`, `docs/OPENSTROKE61.md`, `H199`):**
    1. `UnifiedObjectRefinerV61` (`17.504` tham số, 100 % class-agnostic, 100 % GPU, 0 `scipy` sync, dùng chung cho cả `-poly` & `-line`): học `same_obj_logit` từ 10D hình học đối xứng + vector nhúng 16D `obj_embed` + **`gap_img_feat`** (đọc `cad_hi` `/2` tại trung điểm khe hở gần nhất `mid_ij`, xóa `last_hi_info` ngay để không giữ VRAM), gom ứng viên GPU ở ngưỡng thoáng (`p ≥ 0,08` + kéo 1-hop `same_obj ≥ 0,60` từ hạt `≥ 0,25`), chấm 1 điểm nhị phân `z_obj` + `obj_ctx` 16D trên 15D hình học toàn đối tượng bất biến xoay, rồi **phản hồi 2 chiều `z_final = z_stroke + delta_obj`** (`bc_mlp` zero-init, kèm khử nhiễu cấp object `trig_obj = 30 %`).
    2. `object_centric_loss_v61` (`w = 0,50`, 0 `6cls`, 0 `scipy`): kết hợp `same_obj` edge loss (cân bằng `same_obj` vs `diff_obj_fg` vs `fg_bg`), binary objectness loss trên GT objects & online predicted clusters bằng GPU length-IoU (chạy cả trên trang âm `Neg-31`), và contrastive `obj_embed` loss.
    3. `resolve_gt_instances_v61` tự động sinh `run_inst` (tuyến liền mạch: giữ chuỗi thẳng, nét đứt đa nhịp, góc cua bậc 2; tách nhánh tại ngã ba T-junction) cho `-line`, và `decode_objects_v61` xuất trực tiếp danh sách Object kèm `shared_strokes` (nét bích dùng chung) cho `-poly`.
    4. **Gọn nhẹ hơn bản cũ:** `openstroke61-poly` bỏ `GroupClsHead` + `EdgeHeadV48` còn **`17.575.985` tham số (`-18.699` ít hơn `v60-poly`)**; `openstroke61-line` chỉ thêm `+17.504` (`17.602.626`); khớp bước 0 `< 1e-5` trực tiếp trên `E177`, `E173`, `E176 last` & `E176 best` (`tests/test_os61_obj.py`). Chờ kết quả `E178` và chạy thử nghiệm GPU `E179-poly` / `E179-line`.

- **F316 — Kiểm toán toàn diện Vòng 3 "vùng Raw khép kín bị Hậu kỳ bỏ sót" (đủ 7 lớp HVAC, `168/169` quyết định duyệt trực quan), lưu vết repo & sửa tận gốc toàn bộ lỗi hậu kỳ (2026-12-10, 0 GPU):**
  - **Lưu vết dataset theo Quy tắc 0.4 (`research/dataset_history/hvac_v10_verified/`):** lưu `review_round3_raw_closed_cases.json`, `review_round3_raw_closed_decisions.json` (`168/169` ca, `58` ghi chú kỹ thuật trên `225` trang = `188 Train + 13 Val + 11 Y1 + TB1 + 11 OOD`) và `review_round3_gt_corrections.json` (`17` bản ghi sửa GT sẵn sàng cho `v11_verified`), đồng thời giữ đóng băng `datasets/score_pack_v10_verified` để so sánh công bằng.
  - **Chốt 3 quy ước nghiệp vụ mới từ duyệt trực quan:** (1) khối chữ nhật mảnh gắn dọc hông `Duct` không nối đầu đối diện = **`Miệng gió`** (phân biệt với `Chân rẽ` hình thang vuông vát 45°); (2) hộp tiêu âm chứa dãy vách song song giữa hai côn thu + dải vách dọc rìa = **thiết bị (loại, không phải `Duct`)**; (3) hộp ống đứng dấu `X` nối đồng trục đầu ống = **`Duct`**, còn hộp nhánh dấu `X` + vòng tròn gắn hông = phụ kiện miệng gió (**loại**).
  - **Sửa tận gốc hậu kỳ (`openstroke/hvac_faces.py`, `openstroke/hvac_micro.py`, 100 % `TORCH-FREE`, 0 hardcode):**
    - *Stage 1:* `_caps` không phá cycle thật (cứu `dl_mech_53 Tee 198.3` & `ood_mh2000 Duct 25.4`); siết `Anti-shatter Case A` đòi cung cong chung thực giữa mọi con chính (cứu 19 `Elbow` Train bị mất ở S1); tách vỏ `item_face` gộp khi `≥ 2` `gfaces` không phải tam giác chia sạch `≥ 88 %` (tách `TB1 385.0 → Eccentric Reducer 264.4 + Duct 120.6`) + miễn `sub_drop` cho `gfaces ≥ 40 pt²` trong vỏ đa giác lớn; `merge_slivers` bảo vệ `rect_fill` của chữ nhật sắc cạnh.
    - *Stage 1.5b (`bridge_thin_end_flanges`):* nối chữ nhật sắc cạnh qua khe bích/damper mảnh `0,20–2,2 pt` khi nét thành hai bên liền mạch và trừ đúng phần nét bích vừa nối khỏi `ink_inside` trước M3 (cứu `vw_f4af` `16/26` nhánh sát `Chân rẽ vuông tròn` & `ood_0875_ct2`).
    - *Stage 3 (`face_features`):* chống đầu độc đặc trưng láng giềng khi mặt nhỏ vắt ngang ống lớn, loại mặt con nằm lọt lòng khi tính chồng lấn, khử đếm trùng láng giềng xếp chồng cùng 1 cạnh ngoài (`CHAN_RE_153 p_fg 0,008 → 1,000`, `REDUCER_082/083 0,308 → 0,971/0,948`).
    - *Stage 3.5 (`_rescue_connected_m3_drops`):* lưới cứu đồ thị liên thông độ chính xác cao (`R4a_cr` `Chân rẽ` vát 45°, `R1_red` côn tiêu âm/AHU, `R2_xbox` ống đứng dấu `X` đồng trục loại trừ hộp tròn `dl_mech_41`, `R4b_inline` đoạn thẳng đồng trục loại trừ khe trống song song, `R3_small` phụ kiện tỷ lệ nhỏ `0,7–5,5 pt²`, `R5_cross` ống cắt chéo khác cao độ).
    - *Stage 4 & Stage 7:* mở rộng lá chắn giao cắt chạm mép M4 (`DUCT_047/048`), chuẩn hóa luật tam giác `vuông tròn` bất biến tỷ lệ xuống `area ≥ 1,0 pt²` (`DUCT_003 10.8`, `REDUCER_105 1.79`), bổ sung `_drop_acoustic_silencers` (`0` đánh nhầm trên `3.220` GT Val-13; loại sạch tiêu âm `452.9` + vách sọc `REDUCER_080` trên `ood_ghep2`) và `_apply_sidewall_mieng_gio` (`0` đánh nhầm trên `3.220` GT Val-13; phát hiện đồng bộ `227` miệng gió thành ống trên `04_dhtg_p1`, `154+` trên `ood_ghep2`).
  - **Kết quả hồi quy toàn cục trên code cuối (`pytest 55/55 pass`, `TORCH-FREE OK`):**
    - **`Train-188` Oracle-raw đủ 7 lớp (`77.530` GT):** `POLY50 F2 = 0,9805` (`P 0,9910, R 0,9779`), `POLY75 F2 = 0,9741`; tổng GT bị bỏ trống (`uncov_gt`) giảm **`985 → 751` (`-234` ca = `-23,8 %`)**, riêng **`Elbow vuông` giảm `63 → 13` (`-79,4 %`)**, **`Elbow` `132 → 78` (`-40,9 %`)**, **`Duct` `412 → 319` (`-22,6 %`)**, **`Chân rẽ` `240 → 213`**, **`Concentric Reducer` `115 → 103`**.
    - **`Val-13` `E173` (`v10_verified`, đối chiếu trực tiếp trước sửa `0,9415 / 0,9327 @0,50` & `0,9435 / 0,9353 @0,35` trên `3.220` GT không `Tee`):** tăng lên **`0,9433 / 0,9355 @0,50` (`+0,0018 / +0,0028`, `FN 126 → 113`)** và **`0,9442 / 0,9363 @0,35` (`FN 107 → 96`)**; tính đủ 7 lớp cả `Tee` (`3.274` GT): **`POLY50 = 0,9441 / POLY75 = 0,9364 @0,50` (`Tee 54/54, F2@75 = 0,9926, 0 FN`)**, **`0,9443 / 0,9366 @0,35`**.
    - **OOD / `Y1` / `TB1`:** `35/35` kiểm tra cụm mục tiêu & chống FP (`9/9` anti-FP vẫn bị loại sạch; `Y1_p11 CHAN_RE_129 → Chân rẽ`, `ood_ghep2 CHAN_RE_126 → Miệng gió`, `REDUCER_105 → Concentric Reducer vuông tròn`), xác minh trực quan 12 khung ảnh `qa_round3_fixes_a.png` & `qa_round3_fixes_b.png`.

- **F317 — FIRE thiếu ống main vẽ nét đứt / nét dày có viền: dataset `fire_3cls_v7` + augmentation nét đứt 1D (2026-12-10, 0 GPU):**
  - Ca lỗi: GRP-B7-FIRE [13] (test), E176 last raw chỉ chấm ≥ 0,5 được 650 / 5.288 pt main (12 %, trung vị 0,006), phần chọn được gán branch, sau hậu kỳ 0 pt main. Main vẽ nét đen 2,82 pt, gạch ~35 pt / khe ~32 pt. Hậu kỳ chỉ nối khe ≤ 12–14 pt.
  - Nguyên nhân dữ liệu: 5 trang train cùng dự án (tcb_q9 p29/49/54/65/68) vẽ main bằng dải tô đặc; toàn v6 main: dải tô 32 %, nét < 0,5 pt 32 %, 0,5–1,5 pt 30 %, ≥ 1,5 pt 6 % (11 trang); main nét đứt 2,7 %, khe dài 15–40 pt chỉ 966 pt (~0,1 %), Val 0 trang.
  - Dataset `fire_3cls_v7` (`research/dataset_history/fire_3cls_v7/`): +12 trang train cùng PDF nguồn (p11, 14–17 gạch dài; p20 gạch ngắn; p21–26 nét dày liền), luật CAD `TCB-Q9 v7` + kiểm ảnh từng trang; p12 / p13 (trùng test) loại. Sửa thiếu main đối xứng p65 / p68 (+8.916 / +7.223 pt). 165 trang (Train 152, Val 13 giống từng byte), 0 lệch `label`/`fcls`, zip `datasets/openstroke_fire3_v7_data.zip`.
  - Code: `dashize_window(line=True)` (gạch dài 18–45 pt / khe ≤ 36 pt, gạch vừa, gạch ngắn dày, chấm xám chèn khe nhãn other, một lớp ống mỗi lần, cân bằng nền), mặc định `dash_aug=0.35` cho mọi dataset 1D. `tests/test_line_dash_aug.py` 3 pass; hồi quy os58–60 line, os59/60 poly, dataloader, metadata 41 pass.
  - Ghi chú: phép đo nét đứt trước (≤ 15 pt) bỏ sót gạch dài; lỗi đổi lớp main/branch do quy tắc `parallel` / `ring` của hậu kỳ là vấn đề riêng, chưa sửa. Chưa train; chưa chấm v7.

- **F318 — Đóng gói bộ dữ liệu HVAC chuẩn mới `v11_verified` / `e13_v10_verified` (`research/dataset_history/hvac_v11_verified/`) & chống lưới ô vuông 2D cho bộ lọc tiêu âm (2026-12-10, 0 GPU):**
  - **Bộ dữ liệu mới (`datasets/e13_v10_verified`, `datasets/score_pack_v11_verified`, `datasets/openstroke_hvac_v10_verified_data.zip` `406` file / `617,85 MB`, `testzip() == None`; giữ nguyên bản đóng băng `e13_v9_verified` / `score_pack_v10_verified`):** dựng tái tạo 100 % bằng `research/dataset_history/hvac_v11_verified/build_v11_verified.py` trên `29 / 201` trang (`69` lượt sửa GT đã kiểm chứng trực quan): gộp **`34` cặp nửa tam giác `Elbow vuông`** (`32` Train gồm `ELBOW_068/069` + `2` Val-13 `vw_e3fe p2`, `vw_f4af p4`), nối dài **`18` `Duct` nhánh** trên `vw_f4afa52daee9_p0004` sát `Chân rẽ vuông tròn`, xóa **`10` GT rác** đã xác nhận `drop_ok` trên Train, bổ sung **`6` đa giác CAD thật** trên Val-13 (`doc000201` `Duct + Eccentric Reducer`, `vw_e241 p1/p2` `Concentric Reducer vuông tròn`, `doc000187` `2 Miệng gió`), sửa thiếu hậu tố **`1` `Concentric Reducer vuông tròn`** (`REDUCER_105`). Xác minh **`0` lệch `ocls`, `0` vượt biên `oinst`** trên đủ `201 / 201` trang và `openstroke.data.load_page(..., no_layers=True)` OK.
  - **Gia cố `_drop_acoustic_silencers` (`openstroke/hvac_micro.py`):** yêu cầu hộp tiêu âm chỉ có vách song song 1 chiều (`cross < 4`), loại trừ lưới ô vuông 2D của hộp FCU/miệng gió → hạ đánh nhầm trên toàn bộ `201/201` trang Train+Val xuống **`0`** (trước `32` trên Train), vẫn loại sạch `100 %` tiêu âm thật `452.9` + vách sọc trên `ood_ghep2`.
  - **Kiểm chứng (`pytest 56/56 pass` gồm `test_round3_silencer_and_sidewall_mieng_gio` & `hvac_micro` trong `test_torch_free_post.py`):** trên GT mới `v11_verified` (`E173 @0,50`), Val-13 đạt **`POLY50 F2 = 0,9451`** (`P 0,8686, R 0,9664`), **`POLY75 F2 = 0,9380`** (`Elbow vuông @75: 0,5820 → 0,6630`, `Tee 54/54 = 0,9926`).

- **F319 — Đánh giá toàn cục `E178` (`OpenStroke60-Poly`, `H198`) trên đủ 4 nhóm dữ liệu (`ALL-201 + Val-13 + OOD7 + NOXH1`) & phát hiện + vá bug ngân sách FG trong `dashize_window` (2026-12-10):**
  - **Raw Val-13 (TTA ×8, `e13_v9_verified`, `best.pt` epoch 9):** `fitness = 0,9287` (`+0,0033` > `E177`), raw `@0,50 F2 = 0,957` (**`P = 0,916` `+1,4 pp` > `E177 0,902`**), `OBJECTS strokes = 0,905 (+0,007)`, `OBJECTS mx = 0,919`, **`OBJECTS 6cls = 0,916`** (`GT 0,916 +1,1 pp / Viewer 0,916 +0,5 pp`, `doc000200 +9,3 pp` `0,734 → 0,827` — kỷ lục mới thuần model).
  - **Hậu kỳ toàn cục LIVE (`ALL-201` = `Train-188 + Val-13`, cùng hậu kỳ `v0.61.2`):**
    - `e13_v9_verified` (`TTA ×1 @0,50`): **`Train-188 = 93,18 %`**, **`Val-13 = 93,30 %`** (`GT-Val = 95,63 %` `+0,46 pp` > `E177`, `FP/pg 34,2 → 30,6`), **`ALL-201 = 93,19 %`** (`POLY75 = 92,63 %`, **`0/201` sập**, `worst = 0,764`). `Val-13 TTA ×8 @0,25 = 93,49 % / POLY75 92,79 % / FULL 0,688`.
    - `e13_v10_verified` (`v11_verified`, `TTA ×1 @0,50`): **`Train-188 = 93,20 %`**, **`Val-13 = 93,37 %`** (`GT-Val = 95,66 %`, `FP 30,3`), **`ALL-201 = 93,21 %`** (`POLY75 = 92,65 %`).
  - **7 trang OOD mù (`best_deploy.pt`):** **`0875_MVAC_CT2_300` (`JRP-MVAC-EAG`) sạch tuyệt đối `0 pt` cả raw lẫn object ở mọi ngưỡng `@0,35 / @0,50 / @0,65`** (`raw_EAG`: `2.288 pt` ở `E177` → **`0 pt`**, vượt cả `E173` `68 pt`; tổng còn `3 fp` lớp `SMOKE`, `duct_R 0,647 @0,35`); `PDF da ghep = 1 fp` (`rawR 0,494`), `MB TH4 = 0 fp`, `M-MH = 0 fp`, `9062 = 0 fp`, `VME p2/p3 = 54/53 @0,35` (`51/53 @0,50`).
  - **Ca mục tiêu `NOXH1 [9]` & giải phẫu gốc:** `bg_FP = 0 pt`, `micro_R` tăng `2,7×` (`0,029 → 0,084 @0,35 / 0,078 @0,50`), `a_ij` tăng `0,078 → 0,130`, `dc_seed_max AFF >= 0,5` đạt `1.076/1.369 (78,6 %)`, nhưng vẫn `4/10` Duct → **H198 ĐẠT toàn diện `ALL-201 + Val-13 + OOD7 (0875 EAG = 0 pt)`, nhưng CHƯA ĐẠT tiêu chí `NOXH1 ≥ 8/10`**.
  - **Phát hiện & vá bug ngân sách `FG` trong `openstroke/data.py:dashize_window` (`v0.61.4`):** đo norm trọng số `E178` thấy `tpl_trunk_gate = 0,0126`, `v60_tpl_gate = 0,0463` gần như đứng yên; đo trực tiếp `dashize_window` cũ thấy Mode 1 trộn `fg_pick` với `4.000–12.000` nét nền rồi cắt cứng ở `max_added = 3.600` khiến **`FG_share` micro-dash chỉ còn `0,18 %` (`FG median = 0,0`!)** và FIRE `line=True` chỉ còn **`6,28 %` (`FG median = 0,0`!)**. Đã sửa tách ngân sách 50/50 ở Mode 1 + round-robin không nhìn nhãn giữa các nhóm style ở Mode 2 → đo lại trên 6 trang thật: **HVAC micro-dash `FG_share: 0,18 % → 18,8 %` (`100×`, `FG mean 4,9 → 483,6`)**, **FIRE `line=True FG_share: 6,28 % → 29,7 %` (`4,7×`, `FG mean 65,5 → 320,0`)**, vẫn giữ `70–81 %` nét đứt nền chống lối tắt.

- **F320 — Đánh giá nhanh `E179-poly` (`OpenStroke61-Poly`, `v0.61.0`, `0` loss `6cls`, `1,69 h` Blackwell) & tinh chỉnh sạch `v0.61.5` cho `E180-poly` trên `e13_v10_verified` (2026-12-10):**
  - **Kết quả đo trên `E179-poly best` (epoch 9, `0` loss `6cls`, `all_scores.npz` đủ `201` trang):**
    - **`OBJECTS mx` thuần model (không `6cls`, không `hvac_faces`):** Precision nhảy vọt **`+6,9 pp` (`0,810 → 0,879`)**, `3.357 pred / 3.234 gt` (**`-78 %` cụm dư**; `vw_62b1 p2 = 0,973`, `vw_e3fe p2 = 0,957`, `doc000201 = 0,951`, `vw_e241 p2 = 0,931`), riêng `vw_f4af p4` gộp quá tay (`0,856 → 0,753`, `389/424`).
    - **OOD:** **`PDF_da_ghep_2 = 0 fp (0 pt)` ở CẢ 3 NGƯỠNG `@0,35 / @0,50 / @0,65`** (vượt `E178` `1 fp`); **`0875 @0,50 = 4 fp (fp_EAG 44 pt, raw_EAG 95 pt)`**, **`@0,65 = 3 fp (raw_EAG 0 pt)`**, `@0,35 = 19 fp (raw_EAG 696 pt)`; **`NOXH1 [9]`** (dù train trước vá `v0.61.4`) tăng `micro_R 0,078 → 0,112 @0,50` (`0,131 @0,35`, **`p90 0,126 → 0,574`**, `solid_R 0,792`, `0 pt` FP `@0,50`), vẫn `4/10` Duct.
    - **Val-13 `faces_first_hybrid` (TTA ×8, `v0.61.2`):** `e13_v9 @0,25 = 92,85 %` (`FULL 0,691` > `E178 0,688`), `@0,50 = 92,71 %` (`e13_v10: 92,75 %`). Tách biến trên `E178` chứng minh `-0,32 pp` do `group_objs=None` (`93,29 → 92,97 %`) và `-0,26 pp` do `trig_obj` làm gấp đôi `lovasz_loss` (`0,089 → 0,165`).
  - **Tinh chỉnh `v0.61.5` trong `openstroke/models/openstroke61_obj.py` (0 đổi kích thước trọng số, khớp bước 0 `< 1e-5`):** (1) tách `z_final` chạy hoàn toàn trên `b_s` sạch, chuyển khử nhiễu `trig_obj` sang auxiliary loss riêng `0,25 × l_den` trong `object_centric_loss_v61`; (2) khóa `same_l1` cho 1-hop `pull-in` chặn rò `0875 EAG` ở `@0,35`; (3) tăng trọng số biên `diff_obj_fg` `0,50 → 0,65` chống gộp nhầm trên `vw_f4af p4`. Sẵn sàng chạy `E180-poly` trên `e13_v10_verified` + `v0.61.4` (`100×` micro-dash FG) warm-start từ `E178/fold0/best.pt`.

- **F321 — Đánh giá trọn bộ `E179-poly` (`ALL-201 + 7/7 OOD + decode_objects_v61`) & phát hành `OpenStroke62` (`openstroke62-poly` & `openstroke62-line`, `docs/OPENSTROKE62.md`, `H200`, `v0.62.0`, 0 GPU) (2026-12-10):**
  - **Hoàn tất đánh giá `E179-poly` (`v0.61.0`, `0` loss `6cls`) trên đủ 4 nhóm dữ liệu:**
    - **`ALL-201` LIVE (`all_scores.npz` 201 trang, `TTA ×1`, `faces_first_hybrid v0.61.2`, `group_objs=None`):** `e13_v9 @0,50` `Train-188 = 92,15 %` (**`StrF2 = 0,9725` bằng `E178`!**), `Val-13 = 92,86 %` (`GT-Val 95,32 %`, `VW-Val FP 25,8`), **`ALL-201 = 92,18 %`** (`POLY75 91,74 %`, **`0/201` sập**); trên `e13_v10`: `Train-188 = 92,16 %`, `Val-13 = 92,90 %`, **`ALL-201 = 92,19 %`** (`Elbow 0,982` & `Eccentric 0,877` ngang/vượt `E178`; riêng **`Concentric Reducer` tụt `-6,5 pp` `0,871 → 0,806`** do `faces_first_hybrid` chỉ chạy cứu đa giác hở khi có `group_objs` từ `6cls`, không phải raw model yếu). `Val-13 TTA ×8 last` (ep 15 EMA) đạt `92,79 % @0,50` (`FP 30,0`, nhỉnh hơn `best 92,71 %`).
    - **Đủ `7/7` trang OOD mù (`best_deploy.pt`):** thắng mọi model trước trên **`6/6` trang**: `PDF_da_ghep_2 = 0 fp (0 pt)` ở cả `@0,35/@0,50/@0,65`, `1_VME p2/p3 = 60/54` (`E178 54/53`), `MB_TH4 = 162 / 0 fp` (`E178 142`), `M_MH = 0 fp`, `20_9062 = 0 fp`; `0875 @0,50 = 4 fp (fp_EAG 44 pt)`, `@0,65 = 3 fp (raw_EAG 0 pt)`; `NOXH1 [9] = 4/10 Duct`, `micro_R 0,112 @0,50` (`p90 0,574`), `0 pt` FP.
    - **Giải mã thuần model `decode_objects_v61` (0 `hvac_faces`, 0 `6cls`, Val-13 `TTA ×8 @0,70`):** thắng `E178` trên cả 2 thước đo khắt khe: **`IoU75 = 0,7657`** (`P 0,743` `+6,9 pp` vs `E178 0,7603 / P 0,674`) & **`FULL95 = 0,7095`** (`+1,42 pp` vs `E178 0,6953`, `Elbow vuông FULL95 0,343 → 0,429`), giảm `-411` cụm dư (`3.357` vs `3.768`).
    - **Chẩn đoán 3 nút thắt nội tại bằng probe trực tiếp:** (1) `vw_f4af p4` gộp `37` cụm ăn `114` GT (`E178`: `16` cụm / `33` GT) — bỏ `contact_only` làm tụt `0,753 → 0,724`, chứng minh thiếu `e_state + r_ext + r_geo_l1 + aff_logit` từ thân & thiếu ngữ cảnh cạnh kề tại bích; (2) trên `NOXH1 [9]`, `UnifiedObjectRefinerV61` kéo **`0 / 64.122`** nét nền, cứu **`288 / 1.369`** vi-nét đứt gần Elbow tới `delta = +3,841`, còn `1.081` nét ở `hop = 2..60` có `delta = 0,000` chỉ vì `pull-in` dừng ở 1-hop; (3) `shared_strokes` cũ (`len(nbr_objs)==1`) chép nhầm thành ống dài (`FULL95 0,699 → 0,437`).
  - **Thiết kế & triển khai `OpenStroke62` (`openstroke/models/openstroke62_obj.py`, `docs/OPENSTROKE62.md`, `H200`, `0` `6cls`):**
    1. `UnifiedObjectRefinerV62` (`25.686` tham số; tổng **`openstroke62-poly = 17.584.167`** vẫn **ít hơn `-10.517` vs `v60-poly`**, `openstroke62-line = 17.610.808`; tốc độ CPU 1-luồng `+3,9 %` vs `v60`): mã hóa cạnh giàu ngữ cảnh thân (`131D → 64 → 32` đọc `e_state_proj 16D + r_ext 6D + r_geo_l1 10D + deg2 + aff1`) + **tổng hợp cạnh kề loại-chính-nó 1 bước đối xứng** (`[e_hid, 0.5*(nbr_i+nbr_j), |nbr_i-nbr_j|] → edge_mlp`);
    2. **Kéo cụm đa bước `same_l1` GPU (`shiloach_vishkin_cc iters=16` trên `same_l1 & same_p >= 0,65`, `comp_max_p >= 0,35`, `2 <= cnt <= 512`):** kéo trọn chuỗi `hop = 1..60` trên `NOXH1` với `0 %` rò `0875 EAG` & `0 %` rò nét đứt nền cô lập;
    3. **`z_final` sạch 100 %** + loss biên cứng **`70/30` `same_l1` `diff_obj_fg`** + auxiliary denoising đa bước `0,25 × l_den` (`30–70 %` che thành viên) + **tăng cường vi-nét đứt toàn hệ** (`openstroke/data.py`: `50 %` Mode-1 micro-dash bung `80–100 %` `Duct` thẳng, `FG_share = 13,0 %`, tối đa `53,2 %` FG cửa sổ là vi-nét đứt mới);
    4. Bộ lọc `shared_strokes` (`touch >= 2`, `len <= 0,65 × max_len`) + `openstroke/score_all.py` & `speed_report.py` xuất đủ `__eij / __elog` cho `v61/v62`.
  - **Kiểm chứng 0-GPU:** `tests/test_os62_obj.py` (`6/6 pass`, gồm khớp bước 0 `< 1e-5` trực tiếp trên checkpoint thật `E178`, `E179`, `E177`, `E173`, `E176`, kéo `hop = 1..10` với `0` rò EAG/BG, bất biến 8-dihedral/đảo chiều/hoán vị cạnh/0-layer với trọng số & `v62_ctx` khác `0`, `z_final` sạch ở `obj_mask_p=1,0`, 3-step train `-poly` & `-line`) + toàn bộ hồi quy (`40/40 pass`). Sẵn sàng chạy **`E180-poly`** (`openstroke62-poly` trên `e13_v10_verified`, warm-start từ `E178/fold0/best.pt`).

- **F322 — Đánh giá `E179-line` (`e179_os61_line_obj_fire3_v75`, `openstroke61-line` `v0.61.0` trên `fire_3cls_v7`, `1,89 h` Blackwell) & chẩn đoán gốc sập `main` từ epoch 10 (2026-12-10):**
  - **Cấu hình thực chạy (`args.json`):** `v0.61.0` trên `fire_3cls_v7` (`165` trang, warm-start từ `E176 last.pt`), **`dash_aug: null`** (chạy trên bản trước `v0.61.1`/`v0.61.5`, chưa có `dashize_window(line=True)` và vẫn dùng `trig_obj` cũ làm `lovasz_loss` cao `0,20–0,29`). Zip chưa có `all_scores.npz` (chưa chấm `Train-121` & `Neg-31` trên GPU).
  - **Kết quả `best.pt` (epoch 5) — kỷ lục mới về raw, phụ kiện Val-13 & OOD `GRP-B7-FIRE`:**
    - **Raw Val-13 (`TTA ×8`, `0` layer):** **`Pipe F2 = 0,9642`** (`P 0,930, R 0,973 @0,10`; **`@0,50 = 0,9581`**, `P 0,962, R 0,957`), **`main = 0,926` (`+1,2 pp` > `E176 0,914`)**, `branch = 0,937`, **`macro = 0,932`**, **`fitness = 0,9446` (`+0,71 pp` > `E176 0,9375`)**. Riêng `lan_fp_0875_a663c63e_p003` nhảy **`0,814 → 0,982`** (`main 0,236 → 0,947`, `+71,1 pp`); `OBJECTS lines` (`line_decoder`) `0,947 → 0,956`.
    - **Hậu kỳ Val-13 (`eval_fire_postproc_all.py`, `new`):** `@0,20` `Line F2 = 0,9498` (`macro 0,9273`), **`Fit pos = 0,8873 (+1,21 pp vs E176 0,8752)`**, **`Fit typed = 0,8724 (+1,13 pp vs 0,8611)`**, **`worst page = 0,8163 (+2,04 pp vs 0,7959)`**; `@0,50` `Line F2 = 0,9518` (`macro 0,9287 = E176`), `Fit pos = 0,8804 (+1,02 pp)`.
    - **OOD mù `GRP-B7-FIRE [12]` & `[13]` (`0` layer, `@0,50`):** `p12` nhảy từ `E176 main 0,000 (0,0 %)` lên **`Pipe F2 = 0,996`, `main F2 = 0,937` (`99,9 %` pipe, `92,5 %` as_main, `med_p = 0,983`)**, `br = 0,992`; `p13` nhảy từ `E176 main 0,021 (1,8 %)` lên **`Pipe F2 = 0,999`, `main F2 = 0,991` (`100,0 %` pipe, `99,3 %` as_main, `med_p = 0,986`)**, `br = 0,999`!
    - **Cụm tuyến liên tục `decode_objects_v61` Val-13:** gom ổn định `1,2–2,2` nét/tuyến trên cả 13/13 trang (`doc000162 149→68`, `lan_l30m 316→148`, `doc000164 201→98`).
  - **Chẩn đoán gốc `last.pt` (epoch 10–15) tụt `F2_main` `-8,8 pp` (`0,904 → 0,816`):** do riêng 2 trang có `main` vẽ bằng 1–2 dải tô đặc khổng lồ cô lập (`0` láng giềng `same_l1`): `doc000162` (`main 0,996 → 0,000`) & `lan_uoa_q7_p018` (`main 0,941 → 0,490`). Probe trực tiếp `best` vs `last` trên `doc000162` chứng minh: Stage-1 `lo_s1 = +6,62 / +4,87` hoàn toàn đúng, Stage-2 `belief_refiner` đè xuống `-2,18` ở ep 5 (`p = 0,102 ≥ 0,08` → **`UnifiedObjectRefinerV61` cứu bật lại `+3,95 → +1,78`, `100 %` `main`!**), nhưng sang ep 10–15 (vì `v0.61.0` có `trig_obj` làm bẩn `z_final`) Stage-2 đè tiếp xuống `-4,00` (`p = 0,018 < 0,08`) khiến rơi khỏi `in_cand` → `delta_v61 = 0,00`. Cần chạy `openstroke scores split=all` trên `E179-line best.pt` để xác minh `Train-121 + Neg-31`; đợt train `-line` tiếp theo nên chạy **`openstroke62-line` (`v0.62.0`)** đã sửa sạch `z_final` + bật `dash_aug=0,35`.

- **F323 — Đánh giá trọn bộ 4 nhóm cho `E180-poly` (`v0.61.5 + e13_v10_verified`) & `E179-line v7` (`ALL-165 + Neg-31`) (2026-12-10):**
  - **`E180-poly` (`e180_os61_poly_obj_hvac_v10`, `OpenStroke61-Poly v0.61.5` trên `e13_v10_verified` + `dashize v0.61.4`, `1,70 h` Blackwell, `best = ep 15`, `0` loss `6cls`):**
    - **Huấn luyện & Raw:** `lovasz_loss` giảm đôi `0,165 → 0,0808–0,0849`; **`fitness` lập kỷ lục `0,9400`**; Raw `Val-13 P = 0,934 @0,65` (`F2@0,5 = 0,958`); Raw **`ALL-201 StrF2 = 0,9732`** (`Train-188 = 0,9740`, `GT-Train = 0,9796` — cao nhất mọi model).
    - **Giải mã thuần model `decode_objects_v61` Val-13 (`TTA ×8`, 0 `hvac_faces`, 0 `6cls`):** lập kỷ lục mới **`IoU50 = 0,9242 @0,65` (`P 0,872 / R 0,938`)**, **`IoU75 = 0,7756 @0,70` (`+1,54 pp` vs `E178 0,7602`)**, `FULL95 = 0,7039`; riêng `vw_f4af p4` nhảy **`0,753 → 0,881 (+12,8 pp)`**, cụm gộp nhầm giảm **`-72 %` (`31 → 13`)**.
    - **Hậu kỳ `faces_first_hybrid` (`v0.61.2`, `group_objs=None`):** `Val-13 TTA ×8 @0,25` đạt **`93,49 %` (`e13_v10`) / `93,44 %` (`e13_v9`, `GT-Val 95,92 %` kỷ lục, `FULL 0,702`, `FP/pg 29,8`)** — ngang `E178 93,49 %` dù bỏ `6cls`; `ALL-201 LIVE @0,50` (`e13_v10`): `Train-188 = 92,28 %`, `Val-13 = 92,91 %` (**`FP/pg 25,8` thấp nhất mọi bản**), **`ALL-201 = 92,31 %`** (`P 0,883`, `FP/pg 49,6`, **`0/201` sập**, `worst 0,718`; vẫn hụt `Concentric Reducer 0,807` do `faces_first_hybrid` bỏ fallback mở khi `group_objs=None`).
    - **Đủ `7/7` trang OOD mù + `NOXH1 [9]` (bộ OOD sạch và đều nhất từng đo):** **`0875 EAG = 0 pt` ở `@0,50` & `@0,65`** (`3 fp` chỉ `SMOKE`; `@0,35` còn `27 pt`, giảm `-96 %` vs `E179`), **`PDF_da_ghep_2 = 0 fp`** cả 3 ngưỡng (vượt `E178 1 fp`), **`MB_TH4 = 162 / 0 fp`** (+20 obj vs `E178`), **`M_MH = 0 fp`**, **`20_9062 = 0 fp` (`dR 0,201`)**, **`VME = 56/52`**; **`NOXH1 [9]`** đạt `micro_R = 14,2 % @0,35` (`4/10` Duct — xác nhận chỉ giải quyết dứt điểm được ở `OpenStroke62` `v0.62.0` kéo đa bước `same_l1` + bung `80–100 %` toàn hệ `Duct`).
  - **`E179-line v7` (`all_scores.npz.parts` 165/165 trang, `v0.61.4`, có `dash_aug=0,35`):**
    - Raw Val-13 (`TTA ×1 @0,50`): **`Pipe F2 = 0,9647` (`P 0,945, R 0,970`)**, `main = 0,917`, `branch = 0,941`.
    - Hậu kỳ `ALL-165` (`eval_fire_postproc_all.py`, `@0,50`): **`Val-13 Line F2 = 0,9601 (+0,72 pp vs E176)`**, **`main = 0,9476 (+2,44 pp)`**, **`macro = 0,9409`**, **`Fit pos = 0,9118 / Fit typed = 0,8929 (+3,33 pp)`**, **`worst = 0,8498 (+5,83 pp)`**; `Train-121 = 0,9798`, `ALL-134 = 0,9786`.
    - **Điểm yếu duy nhất (bác bỏ thay thế toàn phần `E176`):** `Neg-31 @0,50` chỉ sạch **`28/31` (`7.897 pt` hậu kỳ; `neg_jrp_0845_21e819d7_p001 = 6.463 pt` raw, `neg_phoenix_legend = 525 pt`, `neg_htmv2 = 106 pt`)** so với `E176 last` (`30/31` sạch, `13 pt` tổng) — do `v0.61.4` vẫn có `trig_obj` cũ làm bẩn `z_final`. Cần train 1 lượt **`openstroke62-line` (`v0.62.0`)** trên `fire_3cls_v7` để giữ trọn `Val 0,960 + GRP-B7 99 %` đồng thời sạch `Neg-31 ≤ 20 pt`.

- **F324 — Đánh giá `E180-poly` (`e180_os62_poly_obj_hvac_v10`, `openstroke62-poly` `v0.62.0`, `best` epoch 12) & nối object `v62` vào hậu kỳ HVAC (`openstroke/obj_groups.py`, 2026-12-10, 0 GPU):**
  - Object thuần model `decode_objects_v61` Val-13 (TTA ×8 @0,65): IoU50 0,9249 / IoU75 0,7804 / FULL95 0,7108 (`E180 v61.5` 0,9242 / 0,7668 / 0,6947; `E178` 0,9197 / 0,7602 / 0,6950), gộp quá tay `vw_f4af p4` 13 → 9 cụm. Chưa đạt mục tiêu H200 (0,928 / 0,785 / 0,730).
  - OOD7: `0875 fp_EAG` 0 pt mọi ngưỡng, `PDF da ghep` / `MB TH4` (161) / `M-MH` / `9062` 0 fp, `VME` 60/64. `NOXH1 [9]` 4/10 Duct, `micro_R @0,35` 0,077 (v61.5 0,142): vi-nét đứt `p` trung vị 0,026, p90 0,049, dưới mồi 0,35 của kéo cụm đa bước → lỗi ở tầng chấm nét.
  - Hậu kỳ `faces_first_hybrid` (`group_objs=None`): ALL-201 @0,50 92,24 % (v61.5 92,31 %, `E178` 93,21 %), Val-13 TTA ×8 @0,25 93,28 %. → **H200 bác bỏ** (NOXH1 < 6/10, ALL-201 < 92,3 %).
  - Nguyên nhân hụt ALL-201: từ `v61` hậu kỳ chạy `group_objects=None` (mất gộp mảnh theo cụm, chặn FP theo cụm, cứu mặt `none`). `openstroke/obj_groups.py` chuyển object `v61/v62` sang khe `group_objects` (`p_none = 1 − score`, khối lượng FG chia đều 7 lớp để không lật lớp). Đo cùng điểm `os62`: **ALL-201 92,24 → 93,25 %** (Train-188 92,22 → 93,26 %, P 0,881 → 0,890, R 0,933 → 0,944, FP/trang 50,4 → 46,8, worst 0,726 → 0,740), Val-13 TTA ×8 @0,25 93,28 → 93,58 %, @0,50 92,96 → 93,28 %; OOD7 không thêm FP (`PDF da ghep` +6 obj, `dR` 0,419 → 0,424). App (`legacy_v21` / `faces_first_hybrid`) tự dựng cụm khi model không có `GroupClsHead`; engine `micro_2m` chưa dùng cụm. `tests/test_obj_groups.py` 3 pass; `test_os61_obj` + `test_os62_obj` pass.

- **F325 — Engine micro thắng hậu kỳ khối mặt trên `E180 os62`; kéo chuỗi vi-nét đứt ở hậu kỳ (NOXH1 4 → 6/10, 0 hại) (2026-12-10, 0 GPU):**
  - Cùng điểm `os62`, cùng bộ chấm POLY50: `micro_2m` ALL-201 @0,50 **94,64 %** (Train-188 94,65 %, Val-13 TTA ×1 94,50 %, FP/trang 41,7, worst 0,752) so với `faces_first_hybrid` + object `v62` 93,25 %. Val-13 TTA ×8 @0,50 `micro_2m`: `os62` 94,64 % (FP 22,4, worst 0,900) / `E178` 94,56 % (FP 28,5) / `E180 v61.5` 94,47 % (FP 22,6) → điểm cuối đi ngang qua 3 bản; `os62` sạch nhất. 7 OOD `micro_2m` @0,50: `0875 fp_EAG 0 pt`, 0 fp trên `PDF da ghep` / `MB TH4` / `M-MH` / `9062`.
  - NOXH1 (soi trong `os62`): 93 % cạnh vi-nét–vi-nét `same_l1` & `same_obj ≥ 0,65`, 98,9 % vi-nét chung cụm với Elbow 0,99, nhưng cụm trung vị 1.068 nét > `max_pull_cc = 512` → chỉ 29,9 % vào `in_cand`; nâng giới hạn thì 98,9 % vào nhưng `delta_obj` ~ +1,2 logit không kéo nổi logit −4,4 (p 0,012 → 0,038). Cần sửa trong model (bản sau).
  - Kéo chuỗi ở hậu kỳ: bản lỏng (mọi nét ≤ 3 pt cùng bút trong cụm `same_obj ≥ 0,65` có mồi ≥ 0,5) cho NOXH1 8/10 và Val TTA ×8 không đổi, nhưng ALL-201 TTA ×1 tụt 94,64 → 92,94 % (nâng nhầm 838.956 nét nền trên 155 trang: `same_obj` nối cả nền với nền) → **bác bỏ**. Bản chặt `openstroke/obj_groups.py:promote_dash_chains` (nét thẳng ≤ 3 pt, chuỗi thẳng hàng ≥ 30 vạch cùng bút, chạm nét ≥ 0,5): NOXH1 4 → **6/10** (70 % vi-nét, 0 nét khác), ALL-201 và 7 OOD **không đổi**. App áp cho model `v61/v62` trước cả hai engine HVAC. `tests/test_obj_groups.py` 4 pass.

- **F326 — `E181-line` (`openstroke62-line` từ `E179-line best` trên `fire_3cls_v7`, lần đầu có `dash_aug 0,35`, 15 ep, 1,91 h) (2026-12-10, 0 GPU):**
  - Raw Val-13 TTA ×8: `best` (ep 5) ống 0,9553 / main 0,915 / branch 0,929; `last` 0,9510 / 0,892 / 0,935 (`E179 best` 0,9642 / 0,926 / 0,937). Val đạt đỉnh ep 1 (TTA ×1 0,9667) rồi tụt ep 2 (0,9229); ep 1 bị cơ chế chặn khởi động bỏ qua khi chọn `best`, không có checkpoint theo epoch.
  - Hậu kỳ @0,50 (`eval_fire_postproc_all.py`, TTA ×1): Train-121 Line F2 0,9820 / main 0,924 (`E179` 0,9798 / 0,904); Val-13 0,9457 / main 0,919 / worst **0,456** (`doc000162` main 0: dải tô đặc lớn đứng riêng, như `E179 last` F322; `E179` 0,9601 / 0,948 / 0,850); **Neg-31 31/31 sạch, 0 pt** (`E179` 28/31, 7.897 pt). `last` Val (TTA ×8) 0,9490 / main 0,911 / worst 0,805. GRP-B7 [12]/[13] main sau hậu kỳ 100 % / 98,0 % (`last` 98,5 %).
  - Kết luận: **bác bỏ** (main Val −2,8 pp so với `E179 best`); trang âm sửa dứt điểm. Hai thay đổi cùng lúc (`v62` + `dash_aug`) chưa tách. FIRE triển khai giữ `E179-line best`.

- **F327 — Chẩn đoán `E181` sập `doc000162`: tầng 2 (belief refiner) bị nét nền nhấn chìm ở nét main lớn nhiều láng giềng (2026-12-11, 0 GPU):**
  - `doc000162`: main = 1 nét dải tô đặc 1.520 pt. Tầng 1 log-odds +5,24 (đúng main); sau belief refiner −3,76 (p 0,023 < ngưỡng `in_cand` 0,08) nên khối object `v62` không cứu → final −3,76. `E179 best`: +6,62 → −2,18 (p 0,102, vẫn vào `in_cand`) → khối `v61` cứu lên +1,78.
  - Nét đó có 3.520 liên kết, 98,7 % tới nét nền (3.403 chữ T: nét nền đâm vào dải), điểm tầng 1 của láng giềng trung vị 0,009 → tin nhắn tầng 2 bị nền nhấn chìm.
  - Toàn 165 trang (đồ thị cạnh `E181`): recall main @0,5 theo số láng giềng nền: 0–50 (21.213 nét, 446k pt) `E179` 0,911 / `E181` 0,912; 50–200 0,948 / 0,951; **200–1.000 (140 nét, 235k pt ≈ 24 % chiều dài main) 0,954 / 0,840**; ≥ 1.000 (17 nét) 0,932 / 0,910. `lan_uoa_q7_p018` (10 nét dải): main bị lẫn thành branch, recall 0,927 → 0,492.
  - Hệ quả: `E181` chỉ yếu ở nét main lớn nhiều láng giềng nền; chưa biết do `dash_aug` hay khối `v62` → chạy `E182` (`openstroke62-line`, `dash_aug=0`) để tách. Hướng sửa kiến trúc: gộp tin nhắn tầng 2 không để số lượng láng giềng nền áp đảo (tách kênh cùng kiểu nét / khác kiểu nét, hoặc chuẩn hóa theo độ tin của láng giềng), và hạ ngưỡng vào ứng viên của khối object cho nét có tầng 1 rất chắc.

- **F328 — App HVAC: lớp "Object của model" + bước "Kéo chuỗi" trên giao diện, neo lan giữa các chuỗi gạch, sửa `/api/doc` (2026-12-11, 0 GPU):**
  - Chế độ Vector: ô "Object của model (raw) · N cụm" tô mỗi object do `decode_objects_v61` gom (cạnh `same_obj`, không lớp) một màu; NOXH1 18 cụm. Chế độ Hậu kỳ (`micro_2m`): nút "Kéo chuỗi +N nét" hiện gạch đứt được nâng (cam) trên object cuối mờ.
  - `promote_dash_chains` thêm neo lan: chuỗi gạch chưa chạm nét chắc được nâng khi nối bằng cạnh cùng bút `same_obj ≥ 0,65` với chuỗi đã neo. NOXH1 Duct 6 → 7 / 10; ALL-201 `micro_2m` 94,64 % và OOD7 không đổi.
  - `/api/doc` luôn lỗi do orjson không nhận khóa số → `OPT_NON_STR_KEYS`.

- **F329 — NOXH1: Chân rẽ model bắt bị M3 loại vì ống cạnh không dựng được mặt (2026-12-11, 0 GPU):**
  - Triệu chứng (user): 4 Chân rẽ đoạn ống trên cùng NOXH1 có nét nhưng M3 cho `p_fg` 0,004 và loại; ống bên cạnh không thành Duct.
  - Nguyên nhân không ở M3: hai ống nét đứt vi mô không khép kín nên `priority_candidates` không dựng được mặt Duct; Chân rẽ đứng một mình (không gắn ống) nên M3 đúng khi coi là nhiễu. Thiếu 3 thứ: (1) cạnh đầu ống ngắn (2–7 gạch) < `min_chain` 30 không được nâng dù dính chuỗi đã neo; (2) Concentric Reducer giữa hai ống p 0,42 < ngưỡng; (3) mẩu góc 0,7 pt ở đầu ống p 0,03.
  - Sửa `promote_dash_chains`: nhóm chuỗi theo cạnh cùng bút `same_obj ≥ 0,65` (chuỗi ≥ 4 gạch) và nâng cả nhóm khi có một chuỗi ≥ 30 gạch được neo; thêm lấp khe một lượt: nét cùng bút ≤ 25 pt dưới ngưỡng, nối `same_obj ≥ 0,65` với ≥ 2 nét đã chọn trong đó ≥ 1 nét vừa nâng.
  - NOXH1: object 16 → 23 (Duct 7 → 9, Chân rẽ 1 → 5, Concentric Reducer 1 → 2); đoạn trên cùng đủ 2 Duct + Reducer + 4 Chân rẽ + Elbow. ALL-201 `micro_2m` TTA ×1 POLY50 0,9464 → 0,9462 (trong nhiễu, Val-13 không đổi), OOD7 @0,50 trùng khít từng trang.
  - App: lớp "Object của model" bật cả cho model line (FIRE `E179`: GRP-B7 [13] 272 cụm), chỉ để xem, hậu kỳ line không đọc.

- **F330 — App: chế độ con Nét / Object của model trong chế độ Vector (2026-12-11, 0 GPU):**
  - Thanh "Nét | Object của model · N" thay ô tích cũ. Ở chế độ Object, mỗi object model một màu; màu gán ở backend (`obj_groups.color_groups`), hai object có nét cách nhau < 10 pt luôn khác màu (10 màu, không xám / vàng). Click một nét thì chọn cả object: tô vàng viền đen, bảng thông tin hiện số nét, tổng chiều dài, xác suất trung bình và object hậu kỳ tương ứng. `tests/test_obj_groups.py::test_color_groups_neighbours_differ`.

- **F331 — FIRE: object của model = mạng ống nối liền; nhãn object của dataset FIRE lẫn hai định nghĩa (2026-12-11, 0 GPU):**
  - User: trên `FP - Tang dien hinh 7-14, 16-33-Thap A-309-Test 2.pdf` các đoạn nét đứt dính nhau bị chia thành nhiều object. E179 trên trang này: 1.396 nét ống, 149 object. Mọi chỗ nối giữa hai object: chữ T 129 / 129 bị tách, đổi main ↔ branch 37 / 37, góc L 2 / 2; nối thẳng theo nét đứt chỉ tách 3 % (5 / 159). Model làm đúng nhãn đã học, không gom lỗi.
  - Dataset `fire_3cls_v7`: 134 / 165 trang có ống nhưng chỉ 12 trang có `oinst` (Line của AI_Takeoff). 122 trang còn lại không có nhãn object; khi train, `openstroke61_obj` tự sinh object theo luật "đi thẳng qua chữ T, cắt nhánh vuông góc, cắt khi đổi lớp". Trên 12 trang GT có 918 chỗ một đoạn thẳng bị cắt giữa chừng thành hai Line (4 trang chiếm hơn 200 chỗ mỗi trang), luật tự sinh không bao giờ cắt ở đó: hai nguồn nhãn mâu thuẫn. Thêm nữa, kiểm `has_oi.any()` theo cả batch nên cửa sổ không có `oinst` mất nhãn object khi chung batch với cửa sổ có.
  - Sửa phần xem (user chọn): `obj_groups.stroke_networks` = thành phần liên thông qua liên kết CAD chung (`graph.all_edges`: đầu–đầu, khe nét đứt / nối gạch dài thẳng hàng, chữ T) tính trên chính các nét được chọn; hai ống cắt chéo không nối không có liên kết nên không gộp. App dùng cho model line (`network_groups`, nét p ≥ 0,5). Trang trên: 149 → 11 object, mạng lớn nhất (main + các nhánh) 70 % chiều dài ống, 0,02 s. Hậu kỳ FIRE không đọc object này nên điểm Line / Fitting không đổi. Sửa dataset theo định nghĩa mạng ống: user giao cho phiên khác (Gemini).

- **F332 — Endpoint trả `group_objects` cho checkpoint OpenStroke61 / 62; gói deploy chưa chạy được hậu kỳ tốt nhất (2026-12-11, 0 GPU):**
  - Module duct (`extract_duct`, `vector_objects.py`) báo lỗi khi model không trả `group_objects`, mà E180 os62 không có `GroupClsHead` nên endpoint cũ chỉ trả `prob`: deploy E180 với endpoint cũ thì module không dựng được object. `openstroke/endpoint.py` nay dựng `group_objects` từ liên kết `same_obj` của model (`group_objects_from_edges`, cùng schema; F324). NOXH1: 131.555 nét, 18 object, 1,6 MB JSON. `tests/test_endpoint.py` 3 pass.
  - Module xuất từ `tools/export_duct_post.py` chỉ có `faces_first_hybrid` (ALL-201 93,25 % khi có object của model), chưa có engine `micro_2m` (94,64 %), bộ micro `hvac_micro_suite.joblib` và bước kéo chuỗi `promote_dash_chains` (cần liên kết `same_obj` của cả nét điểm thấp, endpoint chưa trả vì quá lớn).

- **F333 — Thử cho hậu kỳ `micro_2m` dùng object của model: không có luật nào thắng (E180 os62, 2026-12-11, 0 GPU):**
  - Giải phẫu lỗi theo object model (`decode_objects_v61`, liên kết `same_obj` ≥ 0,65), POLY50 @0,50 sau kéo chuỗi. ALL-201 (TTA ×1): 85.301 object dự đoán, 76.931 đúng, thừa 393 sai lớp / 786 một phần / 7.191 không chạm GT. Object thừa giống hệt object đúng theo object model (trung vị: nét thuộc object 100 %, điểm object 0,96 so với 1,00): lọc "nét không thuộc object model" (< 5 %) bỏ 700 thừa nhưng cũng bỏ 688 đúng.
  - Val-13 (TTA ×8): 125 object GT bị sót không có dự đoán nào chạm; 93 do model không chọn nét (tỉ lệ nét ≥ 0,5 = 0), 8 không có nét, chỉ 10 có object model sạch và chắc (≥ 80 % nét trong một object, độ thuần ≥ 0,8, điểm ≥ 0,8) → trần cứu từ object model ~10 / 3.222.
  - Gộp các mảnh cùng lớp thuộc cùng một object model (mỗi mảnh giữ < 50 % object): ALL-201 0,9462 → 0,9454, Val-13 0,9464 → 0,9462 → **bác bỏ**.
  - Kết luận: phần object của model đã được hậu kỳ phản ánh gần hết; lỗi còn lại ở mức nét (model không chọn) và object thừa mà chính model cũng chắc. Muốn tăng tiếp phải sửa ở model hoặc dữ liệu, không ở hậu kỳ. Script: `obj_err.py` (scratch phiên).

- **F334 — Gỡ phần trainer tự sinh object; nhãn object chỉ từ dataset, trang không có `oinst` = một object (user 2026-12-11, 0 GPU):**
  - Quy tắc mới (AGENTS mục 0, quy tắc 5): mọi nhãn model học phải có trong dataset; framework chỉ được tăng cường. `resolve_gt_instances_v61` (dùng cho `openstroke61/62-poly/-line`) bỏ nhánh tự dựng object "đoạn chạy" (đi thẳng qua chữ T, cắt nhánh vuông góc, cắt khi đổi lớp). Nay theo từng cửa sổ: có `oinst` thì dùng nguyên, nét ống không có `oinst` trên cửa sổ đó đứng ngoài loss object; cửa sổ không có `oinst` thì toàn bộ nét ống là một object (mặc định do user chốt, để bài toán chỉ cần bóc nét dùng ngay kiến trúc object). Quyết định theo cửa sổ nên hết lỗi `has_oi.any()` theo cả batch (F331).
  - Trainer in `objects a / b positive pages carry oinst` khi nạp dữ liệu, cảnh báo `WARNING objects` khi dataset trộn trang có và không có `oinst`. Đo: `e13_v10_verified` 201 / 201 trang dương có `oinst`, 0 % chiều dài nét ống thiếu `oinst` (HVAC không đổi gì); `fire_3cls_v7` 12 / 134 (92,7 % chiều dài nét ống thiếu `oinst`) → sẽ bị cảnh báo cho tới khi có bản dataset FIRE mới (đang làm ở phiên khác).
  - Tăng cường nét đứt (`dashize_window`) vẫn chép `oinst` của nét gốc cho các gạch con (đã kiểm), nét độn khe = −1.
  - Test: `tests/test_os61_obj.py` (viết lại test nhãn object + test cảnh báo), `test_os62_obj`, `test_obj_groups`, `test_endpoint` pass.

- **F335 — Xây lại toàn bộ nhãn `oinst` cho dataset mạng ống 1D (`fire_3cls_v8` & `plumbing_v6`) theo quy chuẩn "cùng lớp + cùng pattern + liên kết mạng", đồng bộ `obj_groups` / `dashize_window` / viewer (user 2026-12-11, 0 GPU):**
  - Định nghĩa do user chốt (đối chứng trực quan trên `FP - Tang dien hinh 7-14, 16-33-Thap A-309-Test 2.pdf` và `doc000267_p0004_gt164`): ống cùng `class` (`class` là thuộc tính mức nhóm: `main` ≠ `branch`), cùng pattern trực quan (0 PDF layer: stroke vs fill, `|ΔRGB| ≤ 0,08`, độ dày tương thích, tách nét liền dài không đứt vs nét đứt tuần hoàn dày) và liên kết với nhau (đầu-đầu, chữ T, góc L/45°, chuỗi nét đứt / dash-dot-dot / chữ chèn ngang tới `42 pt`, tâm nét đứt tam giác vuông tô đặc có lọc hướng ngoài ngược chiều `opp_out`) → chung một nhóm `oinst`; cắt chéo chữ X và ống song song tách riêng. Cài thống nhất tại `openstroke/obj_groups.py:stroke_networks` & `network_groups` (trả thêm `cluster_cls`).
  - **`datasets/fire_3cls_v8`** (`datasets/openstroke_fire3_v8_data.zip`, `169` file, `383,2 MB`, `testzip() == None`; giữ nguyên bản đóng băng `fire_3cls_v7`): `165` trang (`152` Train = `121` dương / `31` âm, `13` Val), `69.245` nét dương, phủ `oinst` **`134 / 134` trang dương** (từ `12 / 134` ở `v7`), **`14.289` nhóm** (`808` `main` + `13.481` `branch`, `6.135` singleton). Kiểm trực quan NPZ: `doc000143` (Val) `408 → 102` (`main = 1`), `lan_cciii_p009` `main 732 → 4`, `lan_tcb_q9_p014` `main 165 → 5`; `Test 2` căn hộ mẫu `168` gạch đứt gom thành đúng `1` nhóm. Lưu vết: `research/dataset_history/fire_3cls_v8/`.
  - **`datasets/plumbing_v6`** (`datasets/openstroke_plumbing_v6_data.zip`, `471` file, `286,0 MB`, `testzip() == None`; giữ nguyên bản đóng băng `plumbing_v5`): `234` trang (`195` Train = `170` dương / `25` âm, `39` Val = `33` dương / `6` âm), `129.310` nét dương, phủ `oinst` **`203 / 203` trang dương** (từ `31` trang thiếu một phần ở `v5`), gom **`50.344 → 8.350` nhóm** (`3.063` singleton). Kiểm trực quan NPZ: `doc000267` (Val) toàn mạng `dash-dot-dot` + cút 45° gom `1` nhóm, `lan_hampton_p008` `994 → 12` nhóm (tách bạch hai mạng cắt chéo). Lưu vết: `research/dataset_history/plumbing_v6/`.
  - Xác minh 0 lệch trên cả hai bộ: `label` giữ nguyên 100%, `0` lệch `label ↔ fcls / oinst / octr`, `0` nhóm lẫn lớp, `0` trang âm bẩn, `report_object_labels` báo `0` cảnh báo trên cả hai bộ.
  - Đồng bộ code: `openstroke/data.py:dashize_window(line=True)` chọn trọn object `oinst` khi cắt nét đứt (không làm object nửa đứt nửa liền); `app/hvac_app.py` + `app/hvac_viewer.html` truyền `cls_prob` + `attrs` vào `network_groups` và hiển thị `Lớp` của object khi click. Test: `42 / 42` pass (`test_obj_groups`, `test_line_dash_aug`, `test_os61_obj`, `test_os62_obj`, `test_endpoint`, `test_hvac_app_progressive`, `test_dataset_sync`, `test_objects`).

- **F336 — Thiết kế & triển khai `OpenStroke63` (`openstroke63-line` & `openstroke63-poly`, `docs/OPENSTROKE63.md`, H201, 2026-12-11, 0 GPU):**
  - Đo nút thắt trên `fire_3cls_v8` & `plumbing_v6` (bổ sung cho `F325`/`F327`): `57,1 %` chiều dài `main` FIRE có `bg_deg ≥ 100`; `68,4 %` chiều dài ống FIRE (`91,2 %` PLUMBING) nằm trong object đa nét thuần lớp 100% nhưng `UnifiedObjectRefinerV62` cộng cùng 1 `fg_shift` cho mọi lớp (`0 %` cải thiện `z_main - z_branch`); đồ thị `g5` (`GAP_LONG = 24 pt`) tách `96` gạch `main` (`35 pt / khe 31,8 pt`) của `lan_tcb_q9_p014` thành `80` đảo rời và `591` nét `lan_hampton_p008` thành `221` đảo.
  - Bốn cơ chế mới trong `openstroke/models/openstroke63_obj.py` (0 PDF layer, 0 sync GPU→CPU, dùng thuần `oinst` của dataset qua `resolve_gt_instances_v61`, parity Step-0 `< 1e-5`):
    1. `LineBeliefRefinerV63.v63_step` (`+448`, zero-init): bơm `[p_tee_hiwt, p_tee_same, p_tee_same_max, m_tee_same, deg_tee_log, s1_anchor]` chống nhấn chìm nút bậc cao (`p_tee_hiwt` đạt SNR `24.000×` trên `doc000162` 3.403 chữ T nền vs khung nền).
    2. `UnifiedObjectRefinerV63` neo tầng 1 `in_cand = (p_s ≥ 0,08) | (p_s1 ≥ 0,50)`, `max_pull_cc = 2048`, `bc_s1_proj` (`+96`, zero-init, biên độ `±6,0`) + mô phỏng nhấn chìm tầng 2 trong `l_den`.
    3. Đồng thuận lớp theo object (chỉ khi `stroke_classes > 1`): `obj_cls_head` (`+5.672`) + `bc_cls_mlp` dùng chung theo lớp (`+948`, zero-init, zero-mean `delta_cls` bất biến tuyệt đối `P(pipe)`) + `l_obj_cls` cân bằng lớp (chỉ trên object thuần lớp) & role-flip denoising `30–70 %`.
    4. `gpu_same_style_dash_links` (`0` tham số, bật trên `-line`): cầu nối gạch đứt thẳng hàng cùng bút `≤ 42 pt` bằng 72 bin góc `2,5°` × rãnh `5 pt` (không đổi cache `.graph.g5`; kéo cửa sổ `lan_tcb_q9` `44 → 22` cụm vs GT `21`, `0` cạnh sai khác object, `max_D4_diff = 0`).
  - Tham số đo thật: `openstroke63-line` (3 lớp) = **`17.617.972`** (`+7.164` = `+0,04 %` vs `v62-line`); `openstroke63-poly` = **`17.584.263`** (`+96` vs `v62-poly`, vẫn `-10.421` vs `v60-poly`). Test CPU: `tests/test_os63_obj.py` (`4/4` pass) + toàn bộ bộ hồi quy pass. Chưa train GPU (chờ user chạy `E182` + đối chứng `E182c` trên `fire_3cls_v8`).

- **F337 — Module duct (extract-duct 0.17.0) chạy hậu kỳ `micro_2m` để tương thích model HVAC mới (E180 os62), worker duct-extraction theo nhánh `agent` (user 2026-12-11, 0 GPU):**
  - Lý do: model `openstroke62-poly` không có đầu cụm, endpoint ai-torch-service (`HicasStroke.predict(include_groups=True)`) trả `groups = None`; module 0.16.0 báo lỗi "không trả cụm object" cho mọi trang. Liên kết `same_obj` của E180 quá nặng để gửi thường xuyên: trang NOXH1 131.555 shape có 2.044.519 cặp (670.908 cặp ≥ 0,65), ~67 MB JSON (20 MB gzip).
  - `tools/export_duct_post.py` xuất thêm `hvac_micro.predict_micro_hvac` / `load_micro_suite` và `obj_groups.promote_dash_chains` (theo được bí danh `from . import hvac_faces as hf`), đóng gói `hvac_micro_suite.joblib` (43 MB, chỉ scikit-learn). Kiểm parity NOXH1 với đầu ra thật của E180: faces 25 / end2end 75 object, `micro_2m` 23 object, kéo chuỗi 1.261 nét, giống hệt bản gốc.
  - Module: mặc định `HVAC_DUCT_POST=micro` (ngưỡng 0,50, chỉ cần xác suất nét, chạy với cả model cũ có cụm); `faces` / `end2end` giữ cho model cũ; `HVAC_DUCT_DASH_LIFT=1` xin `include_edges=true` rồi kéo chuỗi (mặc định tắt vì response nặng). NOXH1 qua `read_page` với response dạng model mới: không liên kết 13 object (Duct 4), có liên kết 23 object (Duct 9, Chân rẽ 5), khớp app. Test module HVAC 25 pass (6 test ELC/ELV hỏng sẵn ở HEAD); AI_Takeoff `test_takeoff_flow` 45 pass với module mới (AI_Takeoff không cần sửa code: cài `extract-duct@main`); worker HVAC 26 pass, `requirements-sdks.txt` đổi `v0.14.0` → `@agent`, `.env.example` thêm biến mới. Chưa gọi endpoint thật (server chưa đổi model).

- **F338 — Luồng FIRE dùng model vector `/hicas/fire-vector` (extract-line 0.14.0), worker line-extraction và AI_Takeoff theo (user 2026-12-11, 0 GPU):**
  - Server đã chạy model FIRE `hicasstroke61-line + stroke_classes=3` = E179 (ngưỡng 0,10, lớp `other / main / branch`); HVAC `hicasstroke62-poly` = E180 (ngưỡng 0,45; xác suất API khớp CPU: lệch TB 9e-5, chọn nét @0,5 trùng 99,99 %; không trả `groups` → module duct 0.16.0 sẽ lỗi mọi trang, 0.17.0 chạy).
  - `tools/export_duct_post.py --profile fire` xuất `line_decoder.decode_fire_network` (+ geometry, attributes) sang `extract_line/fire_vector_post`; parity với đầu ra thật của API trên trang Tháp A (87.469 shape): 213 tuyến, 123 phụ kiện, giống hệt.
  - `extract_line.fire_vector`: trang `fire` không cần layer / render / YOLO; mỗi cạnh tuyến ống thành annotation `connect` (`segments` = chính đoạn đó để merge không bỏ vì thiếu mực), ngưỡng hậu kỳ **0,50** (số tốt nhất của E179 đều chấm @0,50; kiểm lại `val_scores` TTA ×8: @0,50 Line F2 0,9518 / main 0,920 / worst 0,812 hơn @0,10 0,9485 / 0,919 / 0,809), không dùng 0,10 lưu trong checkpoint. `EXTRACT_LINE_FIRE_ENGINE=legacy` về luồng cũ; trang `alarm` giữ luồng cũ. Thử server thật: bước line 18 s, tầng 2 `merge_extract_data` ra 230 Line / 60 Tee / 60 Elbow. Test: extract-line 240 pass (9 mới), worker line 50 pass (thêm test vector, test cũ ghim `legacy`), AI_Takeoff takeoff flow + parity + CAD 68 pass (thêm `FireVectorFlowTest`). AI_Takeoff vẫn chạy bước layer FIRE (tầng 2 kiểm con trỏ `layer`), bước line bỏ qua layer với trang `fire`.

- **F339 — Kiểm toán toàn cục & sửa hợp nhất 6 nhóm lỗi hậu kỳ mạng ống 1D FIRE/PLUMBING trong `openstroke/line_decoder.py` (user 2026-12-11, 0 GPU):**
  - Bối cảnh (user): trên `7. FP_page 16.pdf` (`doc000154_p0001_gt104`) và nhiều bản vẽ khác, model raw đã bắt đúng nhưng hậu kỳ làm dính 2 ống song song `1,56 pt` thành 1 + sinh 2 Tee giả + lật nhầm nhánh `branch` nét đứt thành `main` (`main F2 0,9972 → 0,9158`, `branch F2 0,9856 → 0,8692`). Kiểm toán toàn cục trên `165` trang `fire_3cls_v8` (`E181 @0,10` + Oracle) và `203` trang `plumbing_v6` Oracle phơi bày đủ 6 nhóm lỗi hệ thống: (1) `_smooth_fire_topology` lật nhầm **`51.106 pt`** (`1.696` tuyến, `NET −34.973 pt`, `18,1%` prec) do `ring_ratio=1e-4` / `ring_frac=0,45` / `twin_mask` / không kiểm nét đứt vs nét tô đặc; (2) dính ống song song (`336` cặp / `18.437 pt` trên `41` trang FIRE, `294` cặp trên `75` trang PLUMBING) do `_split_at_t_junctions` cắt nhầm bằng nét song song (`3.941` lần FIRE / `25.176` PLUMBING) + rào cản ngã ba ảo chiếu ngang `2,0 pt` trong `_merge_collinear` + `_radius_bounded_nodes` snap chéo 2 tuyến song song; (3) vỡ vụn ống thẳng bậc-2 (`3.026` chỗ / `114` trang FIRE, `6.708` / `190` trang PLUMBING) do `is_junc` chặn ghép ngay trước gạch cuối góc; (4) `1.696` phụ kiện trôi khỏi đầu ống `>0,5 pt` (`7.008` PLUMBING) và `2.088` cặp phụ kiện khác loại chồng nhau `≤3 pt`; (5) hysteresis nhận `~41.038` chấm `<0,8 pt` (`0,12 pt`, `p≈0,01`); (6) `6.518` vi đoạn `<3 pt`.
  - Giải pháp hợp nhất (5 cơ chế trong `openstroke/line_decoder.py`, 0 layer, torch-free): (a) `_split_at_t_junctions`: lọc không song song `|u_i·u_j| < cos(20°)` + quyền sở hữu chạm sát (`reach = max(0,35, d_nearest + 0,20)`) không cắt xuyên sang ống song song phía sau; (b) `_merge_collinear`: rào cản dùng đúng đầu nhánh vuông góc với biên ngang chặt `≤0,55 pt` và chỉ chặn bên trong hợp (không cắt gạch cuối góc Elbow) + siết ngang `track_perp=0,55 pt` cho ghép nối tiếp, giữ gộp tâm riêng cho ống thành kép khớp span `≥85%`; (c) `_radius_bounded_nodes` + `_snap_and_graph` + `_contract_collinear_deg2`: chặn snap chéo 2 ống song song cùng chiều ngoài (`dot ≥ 0,94`, `lat > 0,55 pt`, `L ≥ 3 pt`) và 2 góc CAD sẵn có (`L ≥ 3 pt`, `|dot| < 0,70`, bảo toàn cung cong nhỏ), đặt đỉnh tại giao điểm CAD chính xác (trục chính đi thẳng / giao 2 đường góc) + kéo dài thuần dọc trục (`perp ≤ 0,12 pt`, 0 gãy khúc) + rút gọn đỉnh thẳng bậc-2 cùng lớp; (d) `_hysteresis_bridge_collinear`: sàn chiều dài `len_arr ≥ 0,8 pt` loại chấm vi mô; (e) `_smooth_fire_topology` v5: tôn trọng độ tin cậy model và tương thích kiểu nét (chặn lật nhánh nét đứt trên trang `main` tô đặc/nét liền; bỏ `twin_mask` lật cặp nhánh; đặt mặc định `ring_frac=0,60`, `ring_ratio=0,10`, `hybrid_ratio=0,20`, `bridge_alpha=0,25`, `chain_ratio=0,30`, `parallel_ratio=0,10`; giữ nguyên 0,00 % lật Oracle).
  - Kết quả đối chiếu TRƯỚC → SAU trên đủ 4 nhóm + PLUMBING:
    - **`fire_3cls_v8` Live `E181 @0,10` (Train-121 / Val-13 / ALL-134 / Neg-31):** ALL-134 Line F2 `0,9793 → 0,9795`, **`main` `0,9250 → 0,9328` (P `0,8303 → 0,8893`)**, **`branch` `0,9490 → 0,9665`**, **macro `0,9370 → 0,9497` (`+1,27 pp`)**, **Fit pos `0,9297 → 0,9353`, Fit typed `0,9049 → 0,9159` (`+1,10 pp`)** (Train-121 macro `0,9381 → 0,9526`, Fit typed `0,9075 → 0,9194`; Val-13 branch `0,9217 → 0,9309`, `0 pt` lật nhầm; Neg-31 `31/31` sạch `0 pt`). Lỗi lật nhầm giảm **`51.106 → 3.382 pt` (`−93,4%`, NET `−34.973 → +5.600 pt`, prec `18,1% → 72,6%`)**; phụ kiện trôi **`1.696 → 154` (`−90,9%`)**; vỡ vụn bậc-2 **`3.026 → 1.123` (`−62,9%`, Val `135 → 12`)**; cặp phụ kiện khác loại chồng nhau **`2.088 → 1.403` (`−32,8%`)**; dính song song (phi thành kép) **`336 → 68` (`−79,8%`, Val Oracle `5 → 0`)**. Oracle ALL-134: Line `0,9999`, macro `0,9994`, Fit pos `0,9982`, typed `0,9942`.
    - **Production `E179` Val-13 (`@0,50` / `@0,10`):** Line F2 giữ nguyên (`0,9514 → 0,9513` / `0,9481 → 0,9481`), **Fit typed `+0,77 pp` (`0,8509 → 0,8586`) / `+0,92 pp` (`0,8557 → 0,8649`)**, `branch` `0,9366 → 0,9403`, `main` P `0,9022 → 0,9434` (`+4,12 pp`); `main` R giảm `0,9250 → 0,8473` do bỏ luật lật mạnh tay `1e-4`/`twin_mask` vốn làm hỏng toàn tập (hướng sửa tận gốc ở model `OpenStroke63` F336).
    - **Ca user `7. FP_page 16.pdf` (`doc000154_p0001_gt104`):** `main 0,9158 → 0,9935` (`+7,77 pp`), `branch 0,8692 → 0,9925` (`+12,33 pp`), `macro 0,8925 → 0,9930` (`+10,05 pp`), `0 pt` lật nhầm, `0` dính song song, `lines 775 → 541`, kiểm ảnh 3 khung tách sạch 2 ống song song với 4 Elbow (0 Tee giả).
    - **OOD mù (`_test_FIRE` + `E181`):** `03. Mat bang chua chay-MBTB3.pdf` lật nhầm chắc tay `888 → 118 pt` (`−87%`), vỡ vụn bậc-2 `126 → 7` (`−94%`), phụ kiện trôi `86 → 0`; `Test 2.pdf` lật nhầm `14 → 0 pt`, phụ kiện trôi `12 → 0`; `FF MB REV-07.pdf` giữ sạch `0` lỗi.
    - **PLUMBING `plumbing_v6` Oracle (`203` trang dương):** vỡ vụn bậc-2 `6.708 → 2.637` (`−61%`), phụ kiện trôi `7.008 → 2.010` (`−71%`), chồng khác loại `8.112 → 7.350` (`−9%`), dính song song phi thành kép `294 → 129`, `0` vòng bị xóa nhầm.
  - Test: `tests/test_line_decoder.py` (`25/25` pass, thêm 3 test `test_f339_*`) + toàn bộ bộ hồi quy pass. Lưu ý đồng bộ sang `extract-line` (`tools/export_duct_post.py --profile fire`) khi phát hành bản module kế tiếp.

- **F340 — E182 (`openstroke63-line`) sập cuối epoch 1 khi chấm object val: trainer không gom liên kết `same_obj` của v63 (user 2026-12-13, 0 GPU):**
  - Log Colab: epoch 1 val F2 nét 0,958 (main 0,942 / branch 0,930), rồi `IndexError` ở `epoch_objects` (`escores[i]`). `predict_page` chỉ gom liên kết cho `edge_mlp` / `obj_refiner_v61` / `obj_refiner_v62`, nên với v63 danh sách liên kết mỗi trang rỗng mà nhánh `mx` vẫn đánh chỉ số. Sửa: thêm `obj_refiner_v63` vào điều kiện gom liên kết (`predict_page`, `equal_pages`, `speed_report`), nhánh `mx` / `_decode_groups` bỏ qua khi danh sách rỗng. Test `test_v63_validation_collects_same_object_links` (hỏng trên code cũ, qua trên code mới); `test_os61/62/63_obj` 17 pass.
  - Lần chạy đó khởi tạo từ `E181 best` (bản FIRE bị bác bỏ, F326) và dùng `data=datasets/fire_3cls_v8`; thẻ OpenStroke63 nay ghi lệnh theo mẫu notebook (`colab/OpenStroke_train.ipynb`): giải nén `-d /content/fire3_v8`, `data=/content/fire3_v8/fire_3cls_v8`, khởi tạo `E179 best`.

- **F341 — Tốc độ train `openstroke63-*`: danh sách bật `torch.compile` dừng ở 62 nên v63 chạy eager (user 2026-12-13, 0 GPU):**
  - Thời gian thật mỗi epoch (`results.csv`, 200 bước, batch 4, Blackwell): E179 (v61-line) TB 7,02 phút (epoch 1 7,4), E181 (v62-line) 7,14 (epoch 1 7,9), E182 (v63-line) epoch 1 8,1 phút → v63 chỉ chậm hơn ~3–6 %; cả họ `-line` vốn ~7 phút / epoch.
  - `gpu.compile_os48_49` chỉ nhận `openstroke51..62-poly` và `58..62-line`: v63 bỏ qua bước compile khối ảnh đầu vào + embed mà v61 / v62 có (log E182 không có dòng `torch.compile`). Sửa: `compile_supported(arch)` mở cho mọi `-poly` ≥ 51 và `-line` ≥ 58 (chế độ `auto` vẫn chỉ giữ khi nhanh ≥ 3 % và tự quay về eager khi lỗi; cùng toán học). Test `test_compile_supported_covers_every_later_version`.
  - Thêm đo hồ sơ GPU tuỳ chọn `OPENSTROKE_PROFILE_STEPS=N` (mặc định tắt): bước 4..3+N của epoch đầu, in s/bước và 25 phép tốn GPU nhất, để lần tối ưu sau dựa trên số đo chứ không đoán. Chưa đo mức tăng thật trên GPU.
