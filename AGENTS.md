# AGENTS.md: OpenStroke - model phân loại nét vector cho mạng ống MEP

## 0. Quy tắc ưu tiên mới nhất — user 2026-11-11 .. 2026-12-17

### Quy tắc cố định bắt buộc (user chốt 2026-12-07 .. 2026-12-17 — không được bỏ qua)

1. **Quy tắc báo cáo độ chính xác & viết README tổng quát (2026-12-07 — tuyệt đối không lặp lại lỗi cũ):**
   - Độ chính xác nét (raw model) chấm trên tập **Val** và **Test (OOD)**; **độ chính xác đối tượng cuối sau hậu kỳ BẮT BUỘC đánh giá và báo đủ trên toàn bộ Train + Val + Test (OOD)** (không bao giờ chỉ đưa kết quả trên 13 trang Val như đánh giá tổng quát; phần nào chưa chạy chấm LIVE trên GPU cho toàn bộ tập Train phải ghi trung thực là chưa chạy, không mập mờ).
   - **Ngôn ngữ trong `README.md` và `tools/gitlab_README.md` PHẢI viết tổng quát, phổ thông để bất kỳ ai không trực tiếp làm dự án đều đọc hiểu ngay:** **TUYỆT ĐỐI KHÔNG** đưa tên file nội bộ, mã bản vẽ, mã thí nghiệm hay viết tắt đặc thù (`0875`, `EAG`, `VME`, `9062`, `M-MH`, `MB TH4`, `PDF da ghep`, `C3-CH01`, `GT5/VW8`, `SQL4`, `E173`, `E172`, `H190`, `F302`, `e13_v7_clean`, `fire_3cls_v5`...) vào `README.md` hay `tools/gitlab_README.md`. Chỉ gọi chung là **tập Train**, **tập Val**, **toàn tập (Train + Val)** và **tập Test (OOD — bản vẽ thực tế ngoài tập huấn luyện)**. Các tên file/mã run cụ thể chỉ lưu trong thẻ nghiên cứu `docs/OPENSTROKE*.md` và sổ cái `research/`.
2. **Quy tắc thẻ nghiên cứu chuẩn OpenOBB (2026-12-07):** Mọi thẻ `docs/OPENSTROKE<N>.md` mới BẮT BUỘC theo đúng **7 mục chuẩn** giống `OpenOBB/docs/OPENOBB24.md` (`1. Bằng chứng`, `2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai`, `3. Chi tiết`, `4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)`, `5. Lệnh`, `6. Kết quả thật`, `7. Phụ lục: kiến trúc theo lớp`), **luôn có `## 7. Phụ lục: kiến trúc theo lớp` gồm biểu đồ Mermaid `flowchart TB` 4 màu chuẩn (`borrowed` / `own` / `newv` / `io`), bảng từng khối mới (`Khối | Lớp | Ra | Tham số`) và bảng tổng hợp tham số (`Phần | Tham số | Tỉ lệ | Nguồn`)**. Xem khuôn mẫu tại `docs/RESEARCH_CARD_TEMPLATE.md`.
3. **Quy tắc đồng bộ GitHub + GitLab (2026-12-07):** **Không chạy `git push origin main` lẻ**; mọi lần push `OpenStroke` bắt buộc đi qua `py -3.12 tools/push_all.py` (đã khóa bằng `.git/hooks/pre-push`) để GitHub (`OpenStroke`) và GitLab (`HicasStroke`) luôn cùng version và đồng bộ sạch không lọt tên nghiên cứu (`LEAK`).
4. **Quy tắc bảo toàn & lưu vết mọi lần sửa dataset vào repo (user chốt 2026-12-09 — bắt buộc):**
   - **Tuyệt đối không để quyết định duyệt nhãn, luật sửa GT hay bản vá dataset chỉ nằm trong thư mục tạm (`scratch/`) hoặc chỉ trong `datasets/` (vốn bị gitignore).**
   - Mỗi khi tạo mới hoặc chỉnh sửa bất kỳ dataset nào (duyệt nhãn thủ công, thêm/xóa/sửa lớp GT, áp luật hình học như tam giác vuông-tròn, tái tạo đa giác CAD, đồng bộ target):
     1. **Giữ nguyên bản đóng băng cũ**, ghi ra phiên bản mới rõ tên trên đĩa (`datasets/<tên>_v<N>_verified`, `datasets/score_pack_v<N>_verified`) để đối chứng.
     2. **Đồng bộ trọn bộ 100% trước khi đóng gói/dùng:** mọi thay đổi ở `gt/*.json` BẮT BUỘC phải đồng bộ lại `label`, `ocls`, `oinst`, `octr`, `pc_cls` vào toàn bộ `*.npz` liên quan (và bộ feature hậu kỳ nếu có), chạy kiểm tra xác minh **`0` lệch giữa `gt/*.json` và `.npz`** trên toàn bộ các trang rồi mới nén `.zip`.
     3. **Lưu vết tái tạo gọn nhẹ vào chính repo Git tại `research/dataset_history/<phiên_bản>/`** (được whitelist trong `.gitignore` cho text/JSON/Markdown/script `.py`, cấm commit nhị phân `.npz`/`.zip`/ảnh/weights; thư mục này nằm ngoài `ALLOW` của `tools/push_all.py` nên không bao giờ lọt sang GitLab):
        - `README.md`: bản gốc xuất phát, danh sách luật/quyết định đã áp, bảng đếm số trang/object thay đổi, kết quả xác minh `0` lệch và tên thư mục/file zip đầu ra.
        - Toàn bộ file quyết định duyệt nhãn của user (`*decisions*.json`, `*cases*.json` không nhúng ảnh base64) và nhật ký chi tiết (`*changelog*.json`).
        - Script tái tạo/đồng bộ (`*.py` đặt trong thư mục đó hoặc `tools/`) để khi cần rebuild dataset từ nguồn gốc hoặc chuyển sang máy khác vẫn áp lại đủ 100% nhãn đã duyệt.
     4. Ghi 1 mục ngắn trong `research/LEDGER.md` trỏ về `research/dataset_history/<phiên_bản>/` để mọi phiên agent sau đều thấy ngay và dùng đúng bản chuẩn mới nhất.

5. **Nhãn chỉ đến từ dataset, framework chỉ được tăng cường (user chốt 2026-12-11 — bắt buộc, F334):** mọi nhãn model học (nét, lớp, object `oinst`) phải có sẵn trong dataset; code train không được tự gom nhóm hay tự sinh nhãn theo luật. Muốn object theo định nghĩa nào thì sinh `oinst` lúc build dataset (từ GT, từ luật hình học viết riêng, hoặc gán tay) và lưu vết theo quy tắc 4. Ngoại lệ duy nhất (user chốt): trang không có `oinst` thì mặc định toàn bộ nét ống của trang là một object, để bài toán chỉ cần bóc nét dùng ngay kiến trúc object; trainer in cảnh báo khi dataset trộn trang có và không có `oinst`.

6. **Tuyệt đối không gán nhãn chữ vector & ưu tiên nguồn gom nhóm `Line` kết hợp `Line vector` (user chốt 2026-12-17 — bắt buộc, F357):**
   - **Không gán nhãn `y = 1` cho bất kỳ chữ vector nào** (cả chữ inline trong kiểu nét `CW/HW/HWR/HWS/PWG/PWT/TR/TX/TB/TM/MG/KI/H/M` lẫn chữ chú thích/chỉ dẫn `DN..`, ký tự đơn lẻ hay chân chữ chạm ống) trên mọi bộ môn; gán nhãn chữ vector gây nhiễu dữ liệu khiến model khó học và vỡ `oinst`. Phân loại/gán tên loại ống làm ở hậu kỳ: model bắt sạch nét ống, bộ bắt text lấy chữ, hậu kỳ đối chiếu ống cắt qua text để gán tên loại ống.
   - **Khi lấy dữ liệu từ web gán nhãn (Data Studio):** tận dụng trực tiếp nhãn đối tượng `Line` (đã có sẵn gom nhóm thủ công từng item, dù lưu dưới tên lớp `line1..line8`) để ánh xạ `oinst` lên các nét vector sạch từ `Line vector` (bảo toàn ranh giới 2D của `Line vector` không kéo sơ đồ 3D vào `y = 1`, đồng thời dùng `stroke_networks` tách theo `line1..line10` làm fallback cho nhánh/trang `Line` chưa phủ), rồi kiểm toán trực quan toàn diện trước khi chốt dataset.

### Các quy tắc nền trước đó (user 2026-11-11 .. 2026-12-01)

Các quy tắc dưới đây thay thế những hạn chế cũ mâu thuẫn ở mục 3/4 và các thẻ version trước. Gợi ý của user để tham khảo; agent tự nghiên cứu, không hỏi lại các quyền đã cấp.

1. **Mục tiêu bắt buộc:** model HVAC end-to-end ảnh + vector **không layer**, ra object kèm tập nét của từng object, cần hậu kỳ nhẹ. **F2 object >= 0,80 trên dữ liệu giữ ngoài huấn luyện** là điều kiện trước khi mở rộng thêm nguồn dữ liệu. Điểm train, mAP hộp hoặc F2 foreground không thay cho F2 object. Chưa có kết quả thì ghi chưa đạt/chưa đo, không hứa accuracy trước khi train.
2. **Nguồn dữ liệu:** chỉ dùng các bản GT hiện có của AI_Takeoff/bộ GT user đã cung cấp. Không tự thêm Viewer/web, dữ liệu ngoài hoặc nhãn giả từ pipeline/model vào train. Kiểm provenance từng trang và tách rõ GT với pseudo; không gọi tổng cả hai là số trang GT. Nếu cần dùng pseudo hoặc nguồn mới, chờ một chỉ dẫn mới rõ ràng của user.
3. **User đã cho phép tự chia train/val/test và tăng cường dữ liệu.** Không cần hỏi duyệt lại fold. Chia theo PDF, ưu tiên giữ cả dự án ở cùng một phía; các bản trùng, trang cắt, tile và bản augmentation của một nguồn không được rò sang phía khác. Đóng băng manifest và seed trước thí nghiệm. Test giữ kín khỏi chọn kiến trúc, epoch, ngưỡng và hyperparameter. Có thể dùng grouped cross-validation khi số PDF ít. Khi đổi split, đối chứng và bản mới phải chấm cùng split/protocol; không so số khác split như một cải thiện kiến trúc.
4. **Augmentation được phép trên GT train:** crop/zoom, biến đổi hình học, kiểu nét, hoặc ghép object từ GT nếu bảo toàn đúng lớp, tọa độ, đường cong và membership/pid/inst. Phải biến đổi ảnh, vector và nhãn cùng nhau. Không dùng nhãn val/test để chọn nét, tạo training sample hay sinh đặc trưng; không augment tập chấm. Không sửa GT gốc.
5. **Metric:** báo F2/P/R object, từng lớp và từng trang; ghi nguồn GT, split/cohort, protocol và độ phủ object có nét. Ngưỡng/best checkpoint chọn trên val, test chỉ dùng kiểm tra cuối theo protocol đã đóng băng. Mốc 7 trang HVAC7 cũ là phép so sánh lịch sử; nếu chọn split khác phải báo riêng và có baseline cùng split. Giữ cả lỗi trang sập trong báo cáo, không chọn/lọc trang dễ để đạt 0,80.
6. **Ưu tiên nghiên cứu kiến trúc trước khi thêm data:** cô lập việc sinh object, tách instance, membership và xếp hạng điểm. Thêm module/loss cần giả thuyết, đối chứng và tiêu chí trước khi chạy; không đổi nhiều recipe rồi quy hết cho kiến trúc. Giữ nhánh E69 làm đối chứng, kiểm tương thích/khởi tạo phần được kế thừa. Chưa đạt 0,80 thì tiếp tục nghiên cứu trên GT đã đóng băng và báo trung thực giới hạn.
7. **Quyền đã cấp vẫn hiệu lực:** chủ động nghiên cứu, sửa code/test và đưa phần đã kiểm lên main theo quyền push trước đó. Không sửa repo OpenOBB; AI_Takeoff/GT/DB/cache chỉ đọc; không commit data/weights/secrets; không train hoặc infer/chấm model dài trên CPU local. Thí nghiệm GPU của v15 do user chạy Colab và gửi log.

8. **Quy trình nghiên cứu bắt buộc như OpenOBB:** mỗi version kiến trúc mới có thẻ `docs/OPENSTROKE<N>.md` **trước khi train**. Thẻ gồm: bằng chứng/lỗi của version trước; mục tiêu; giả thuyết; kiến trúc và luồng dữ liệu; cách triển khai/khởi tạo/tương thích; dữ liệu/split/augmentation/metric; baseline và ablation; kỳ vọng định lượng ghi trước; tiêu chí đạt/bác bỏ; kiểm thử; mã nguồn/commit và lệnh Colab xuống dòng; kết quả thật; điểm yếu và hướng version sau. Tham khảo `docs/RESEARCH_CARD_TEMPLATE.md`. Không dùng kỳ vọng thay kết quả.
9. **Vòng lặp làm việc:** agent tự chọn hướng → viết thẻ/đăng ký giả thuyết → triển khai code, kiểm thử, push main đã được cho phép và đưa lệnh train hợp lệ → **user train và gửi log** → agent đánh giá F2/P/R, hội tụ, lỗi theo trang/lớp so với đối chứng → ghi ledger/kết quả vào thẻ → thiết kế version mới khắc phục đúng điểm yếu. Không chờ user chọn từng quyết định kỹ thuật, không lặp hướng đã bác bỏ khi chưa có bằng chứng mới. Chưa triển khai thì ghi rõ thiết kế/chưa chạy, không đưa cờ CLI chưa tồn tại. Mốc chung vẫn F2object>=0,80 trên GT hiện có; được augment và tự chia tập trong phạm vi mục0.
10. **User 2026-11-11 (Claude):** ý kiến kiến trúc của user chỉ để tham khảo, agent toàn quyền chọn hướng. Ứng viên v16 (chưa code, chờ log E99 / E99c): bộ giải mã một model, ba bước lặp: (A) nét đề xuất truy vấn với R cao, không bỏ nét nào (khác cổng cứng v11); (B) ảnh xác nhận từng vùng qua RoI xoay suy từ tập nét của truy vấn; (C) masked attention chỉ trên nét trong vùng để bắt chính xác nét. Thêm: lượt tinh chỉnh theo vùng object không cap token (ống dài qua nhiều ô, nét ngắn bị bỏ do 8.192 token).
11. **Framework train gọn như OpenOBB:** cái gì để mặc định được thì không đưa lên lệnh. Lệnh Colab chỉ gồm `data model epochs project name` và đúng cờ thí nghiệm (`openstroke.obb.cli.vector_defaults`). Không thêm cờ tiện ích khi không cần (đã bỏ `pilot_epochs`). **Mọi lệnh train đưa cho user thêm `scores=true`** (từ `v0.64.3`, user 2026-12-16): train xong tự chấm `best.pt` trên toàn bộ trang (`split=all`, `TTA ×1`) → `<fold>/all_scores.npz`; **không tạo cell `openstroke scores` riêng** (lệnh riêng chỉ để chấm lại checkpoint khác).
12. **Không ra version mới khi chưa biết loại nút thắt (F107, 2026-11-11):** v10–v19 đều là đầu ra mới trên cùng thân E69/E85, tất cả ≤ E69 0,511. Mỗi run in F2 object trên 3 trang train cạnh val (`train_f2_pages`); version mới chỉ khi probe cho trần tăng ≥ 0,10 và chẩn đoán train/val chỉ đúng loại nút thắt (underfit → dung lượng/ngữ cảnh/thời gian train; overfit → tổng quát).

13. **User 2026-11-23: cho phép dữ liệu Viewer HVAC, có điều kiện** (nới mục 0.2 cho riêng nguồn này). Chỉ dùng trang Viewer HVAC (dự án #19,
    có vector) **sau khi dự án được mở lại và trang được rà lại**: trạng thái `completed`, gán đủ mọi ống trên trang, đúng 6 lớp chung. Agent kiểm độ
    phủ và tính nhất quán trước khi đưa vào train, loại trang không đạt; tách rõ GT AI_Takeoff với Viewer trong manifest và báo cáo. Đánh giá chính
    vẫn trên GT5 giữ ngoài; mỗi lần thêm Viewer có đối chứng GT-only cùng split/protocol. Kế hoạch: `docs/VIEWER_HVAC_DATA.md`. Nhãn giả từ
    pipeline/model vẫn cấm.
    **User 2026-11-23 (sau E135b):** được dùng ngay 171 trang Viewer HVAC đã có trong e12 (Labels V1, chưa rà) cho thí nghiệm, chỉ ở phía train,
    luôn có đối chứng GT-only cùng giao thức và chấm trên GT5 sạch + Viewer8 (E135c, H155). Bộ trang đã rà lại vẫn là mục tiêu dài hạn.

14. **User 2026-11-23: cho phép tiền huấn luyện tự giám sát trên kho PDF HVAC chưa gán nhãn** (`datasets/hvac_corpus`, `tools/hvac_corpus.py`).
    Chỉ che nét và tái tạo đặc trưng, không đọc nhãn, không tạo nhãn giả; bỏ trang thuộc PDF hoặc trùng nét với trang val (`tools/make_pretrain_corpus.py`).
    Gán nhãn tự động (thầy) trên kho này vẫn dừng như trước.

15. **User 2026-11-27 (quy tắc đánh giá toàn cục bắt buộc cho mọi model và hậu kỳ):**
    - **Cấm vá từng lỗi rời rạc theo triệu chứng trước mắt.** Trước khi sửa hậu kỳ hoặc tối ưu model, bắt buộc phải **liệt kê toàn bộ các nhóm lỗi đồng thời** để có cái nhìn tổng quan nhất rồi thiết kế giải pháp hợp nhất, tránh sửa lỗi này làm hỏng lỗi khác.
    - **Mọi đánh giá model và hậu kỳ bắt buộc chấm trên toàn bộ 4 nhóm dữ liệu hiện có** (tách riêng Train và Val trong báo cáo, không tune/chọn siêu tham số theo Val):
      1. **Tập Train** (ví dụ toàn bộ `188` trang `GT20-Train + VW168-Train` của `e13_v4`),
      2. **Tập Val** (`GT5-Val + VW8-Val` — cả Oracle lẫn dự đoán Live của model trên `score_pack_v4_val`),
      3. **Các file test tổng quát OOD** (`VNG-2`, `0875-MVAC`, `UAT_clean`, `9062` và các ca mẫu kiểm chứng hình học như cắt nhau/cút đôi),
      4. **Các file/ca cụ thể được user nhắc tới trong lượt prompt đó** (ví dụ `MB TH4.pdf`, ảnh lỗi chụp màn hình, trang khó nhất cùng dạng).
    - Mục tiêu tối thượng là **độ chính xác tổng quát cao nhất** trên toàn bộ hệ thống.

16. **User 2026-12-01 (tổng quát trên bản vẽ lạ là mục tiêu chính, F279):** agent toàn quyền chọn / bỏ bước tiền xử lý, sửa kiến trúc hay hậu kỳ,
    miễn pipeline mới tổng quát và xử lý tốt bản vẽ không có trong train / val. Chấp nhận F2 train / val tụt khoảng 0,5–1 % nếu bản vẽ lạ tốt hơn rõ.
    **Tiền xử lý chỉ được trích xuất và biểu diễn không mất thông tin** (trích PDF, tách path gộp có giữ chỉ số gốc); không viết lại hình học / kiểu
    nét của đầu vào model (lỗi F270). Bất biến với cách xuất PDF học bằng augmentation; chuẩn hóa hình dạng đầu ra làm ở hậu kỳ. Mỗi model mới
    phải qua `tools/eval_ood_hvac.py` (OOD mù + stress) trước khi thay model đang dùng; mọi thay đổi tiền xử lý dùng chung phải chấm trên mọi hệ.

10. **User 2026-11-11, điều kiện bắt buộc:** nhánh ảnh có thể tham khảo OpenOBB (repo chỉ đọc); nhánh vector phải tham khảo/đối chiếu kiến trúc SOTA vector/CAD từ bài gốc trước khi chốt. Mỗi thẻ ghi nguồn, cơ chế lấy/bỏ, thay đổi cần cho HVAC không layer, chi phí và ablation; không chỉ gắn tên SOTA hoặc lấy PQ benchmark khác làm kỳ vọng F2 HVAC. Code gốc mới phải phù hợp license; không tự import code/weights hạn chế.

11. **Pilot và tốc độ (user2026-11-11):** user chạy10/20epoch đểsànglọc rồi mới fullkhoảng50. Đây làquytrình, khôngđảm bảođiểmtăngtuyếntính. GiữlịchLR/optimizer/EMA khiresume;ghi kỳvọng10ep0,60/20ep0,70/50ep0,80trướcGPU vàđánhgiálogtrướcquyếtđịnh. Tốiưu train/infercùngaccuracy;khôngcắtthôngtin/giảmkiếntrúc đểclaimnhanh. User yêu cầukhôngchạytest/modelCPUthêmtrongphiênnày;đẩycodeđãcóvàđưalệnhColab.


> **User 2026-11-10:** agent chủ động nghiên cứu OpenStroke. Gợi ý của user dùng làm tham khảo; chọn hướng theo bằng chứng và ghi giả thuyết, đối chứng, tiêu chí trước khi chạy. User duyệt push phần training OpenStroke11 lên GitHub main.

> **User 2026-11-11 / F93:** bỏ phụ thuộc dư trong workflow v12. Dataset đã đủ inst/pid/classes để chấm F2 vector trực tiếp; score_pack chỉ optional legacy. Protocol dataset_vectors.sampled8.v1 (8 điểm), không so lẫn số exact/e6 cũ. Không đổi fold/loss/model.

> File bàn giao cho mọi coding agent. Đọc hết trước khi làm gì. Cập nhật mục 8 (trạng thái) và mục 9 (nhật ký) sau mỗi bước.
> **User 2026-11-06: không bao giờ sửa repo OpenOBB (`F:/Source_code/OpenOBB`). Kiến trúc mới cho bài toán HVAC không layer nằm trong OpenStroke, hai version song song: A = model nét + `obj_head` (`docs/OPENSTROKE7.md`), B = `openstroke/obb/` (bản chép gói OpenOBB + nét vector vào, nét của từng object ra; `docs/OPENSTROKE8.md`, lệnh `openstroke obb ...`). `openstroke/obb` có mã của OpenOBB: hỏi user trước khi push lên GitHub (Colab cài repo qua GitHub).**
> Repo mới, tách khỏi OpenOBB (`F:\Source_code\NEW_architecture`) vì đây là bài toán khác: không detect box trên ảnh, mà
> **gán nhãn cho từng nét vector** của PDF. Kế thừa ý tưởng của OpenOBB và các kiến trúc SOTA, không import OpenOBB lúc chạy.
> Kế hoạch này được lập ngày 2026-10-20 trong một session AI_Takeoff; số liệu dưới đây đo ngày đó.

## 1. Mục tiêu

Một model, một logic hậu kỳ. Model đọc toàn bộ nét vector của một trang PDF và trả về cho **mỗi shape** đúng một trong hai
nhãn: `true` (nét thuộc mạng ống) hoặc `other` (mọi thứ còn lại). Logic HVAC/FIRE hiện có của AI_Takeoff nhận các nét `true`
và làm phần còn lại (nối nét đứt, topology, fitting, DN).

Model này thay **toàn bộ chuỗi** layout → chọn layer → crop theo axis → line model cho luồng mạng ống. Lý do: chuỗi đó sập cả
trang khi một cổng cứng sai. Bằng chứng trong AI_Takeoff:
- `0875-FP-CT2-C2Z1-303.pdf`: bước chọn layer FIRE lấy nhầm layer kiến trúc, F2 0,97 → 0,22.
- `7. FP_page 16.pdf`: box axis cắt mất 47,8 % chiều dài ống GT, F2 0,18 (0,75 khi bỏ crop).
- Classifier layer PLUMBING đổi model trên server mà không báo, cho `orther` toàn bộ.

Ngoài phạm vi (luồng khác, để nguyên): sprinkler, fan, soft pipe, thiết bị trong bảng symbol, Tee/Elbow FIRE (sinh từ topology),
ống nước HVAC (luồng water-pipe riêng của FIRE; **mặc định bỏ, user chưa chốt**), ELCV.
**PLUMBING:** từ 2026-10-20 user cho thêm GT PLUMBING làm dữ liệu train (nét ống nước giống ống FIRE; nhãn theo quy tắc FIRE, line
`Ống…`). Có cắm model vào luồng PLUMBING của AI_Takeoff hay không là việc sau, user chưa chốt.

## 2. Nhãn (đã chốt với user)

- **Đơn vị = một shape** trong payload `split_countfire` (`shapes[i]`, có thể chứa nhiều item `l`/`c`/`re`/`qu`). Không tách nhỏ.
  Nét đứt trong các PDF này đã bị CAD bung thành nhiều shape ngắn riêng (không trang nào dùng thuộc tính `dashes`): mỗi đoạn
  ngắn nằm trên ống là `true`.
- **FIRE:** shape `true` khi phần lớn chiều dài nằm dọc `Line` của GT (dung sai khoảng 2 pt).
- **HVAC:** shape `true` khi phần lớn chiều dài nằm **trong** polygon `Duct`, `Elbow*`, `Concentric Reducer*`,
  `Eccentric Reducer*`, `Chân rẽ*` của GT. Không dùng quy tắc "nằm trên viền": đo trên hai trang, phần lớn nét trong-mà-không-trên-viền
  thuộc chính các layer ống gió (`M-_MEVSEQFR_E0_N_` 6.206 shape...), do polygon GT chỉ xấp xỉ cung Elbow.
  **Sửa 2026-10-20 (user duyệt, nhãn v2, sổ cái F18 / F20):** shape trong polygon chỉ là `true` khi phần lớn chiều dài nằm trên viền
  polygon (≤ 2 pt) **hoặc** layer của nó có ≥ 50 % chiều dài nằm trong ống gió trên trang đó. Nét bộ môn khác bị ống gió đè (kiến trúc,
  kết cấu, bãi xe, nội thất, chữ ghi chú) là `other`. Code: `labels.refine_hvac`; dataset `datasets/e2`.
- **Nhãn v3 (user 2026-11-03: chỉ nét của GT là `true`, kết quả phải giống GT; sổ cái F56):** nét tạo nên đối tượng GT, không phải mọi nét nằm trong nó. `true` khi ≥ 50 % chiều dài cách cạnh GT ≤ 2 pt và lệch hướng với cạnh đó ≤ 20°, HVAC còn phải trong polygon; bỏ nhóm kiểu nét có < 10 % đạt, nét lưới, nét tô; thêm cung nối giữa hai đoạn ống. Code: `openstroke/relabel.py`; dataset `datasets/e5`. Hai quy tắc trên là nhãn v2 (`datasets/e2`, `e3`), giữ để đối chiếu.
  **Bổ sung E55 (F60):** bỏ thêm shape gấp nhỏ (chéo ≤ 10 pt, dài ≥ 3 lần chéo) và nhóm kiểu nét < 50 % trên GT mà thêm vào độ phủ < 10 % chiều dài của nó. Dataset **`datasets/e6`**, dùng cho mọi run từ nay.
- **Mọi thứ khác là `other`.** Không có nhãn `ignore` (quyết định của user).
- Đường cong bezier phải lấy mẫu dọc cung khi đo, không dùng dây cung nối hai đầu.
- **Chỉ dùng object của group `primary` và `reference`.** Group `detected`, `water`, `detection` là bản debug (output AI chưa
  qua người sửa), xem `AI_Takeoff/BE/app/evaluate.py` `DEFAULT_GROUPS`. Dùng chúng là dạy model chép lỗi cũ.

## 3. Nguồn dữ liệu (chỉ đọc)

- DB: `F:\Source_code\AI_Takeoff\BE\data\ai_takeoff.sqlite3`, bảng `ground_truths` (`pages_json` → `objects` có `shape_name`,
  `kind`, `group`, `vertices` ở hệ `display_top_left`) và `documents` (`filename`, `sha256`, `stored_name`). Mở `mode=ro`.
- Payload nét: `F:\Source_code\AI_Takeoff\BE\data\drawings\document-NNNNNN\page-PPPP.vK.json.gz`, lấy bản `K` lớn nhất không
  có `.view.`. Đây đúng là input mà SDK HVAC/FIRE nhận. Shape có `items`, `type` (`s`/`fs`), `color`, `fill`, `width`, `dashes`,
  `closePath`, `layer`, `seqno`, `rect`.
- **Toạ độ:** payload của `pdf_etl.run_pipeline` đã ở hệ display top-left, trùng hệ với GT. Đã kiểm trên `H1_KS.pdf` (`/Rotate 270`,
  2384 × 1684): giữ nguyên toạ độ thì 30,05 % điểm mực rơi vào ống GT, xoay 90° hai chiều chỉ 13,94 % / 13,61 % (mức ngẫu nhiên).
  Bộ chuyển nhãn vẫn phải có chốt kiểm theo trang, kiểu `calibrate_rotation` trong `AI_Takeoff/BE/app/geometry.py`: chọn phép biến
  đổi có độ phủ mực cao nhất và từ chối trang nếu kết quả không rõ ràng.
- **Không bao giờ ghi** vào DB, cache hay bất kỳ file nào của AI_Takeoff. Ground Truth là input chỉ-đọc; chỉ người dùng sửa GT trên UI.
- Dữ liệu dẫn xuất (npz, manifest) nằm trong `datasets/` của repo này, gitignored. Không commit dữ liệu hay weights.
- Code model không import PyMuPDF (AGPL). Chỉ đọc payload JSON đã có.

### Kiểm kê GT (2026-10-20)

| | FIRE | HVAC |
|---|---|---|
| Trang có GT, sau khi bỏ trùng theo (sha256, trang) | 11 | 25 |
| PDF khác nhau | 10 | 16 (10 trang của `Y1_10-20.pdf` là một dự án) |
| Object trong phạm vi (primary) | `Line` 4.247 | `Duct` 3.171, Elbow 1.264, Reducer 740, Chân rẽ 717 |
| Shape mỗi trang | 50k–364k | 32k–812k |

Đo 6 trang (`research/probes/purity_probe.py`, chạy từ `AI_Takeoff/BE` bằng `.venv` của nó):

| Trang | Hệ | Shape | Shape 1 item | Shape `true` | Shape trộn 10–90 % |
|---|---|---|---|---|---|
| `7. FP_page 16.pdf` (doc 35) | FIRE | 243.547 | 91,9 % | 4,0 % | 337 |
| `02.DN-TT-FP-BLOCK A_R1-Model.pdf` (doc 62) | FIRE | 152.255 | 69,3 % | 7,3 % | 3.333 |
| `0875-FP-CT2-C2Z1-303.pdf` (doc 60) | FIRE | 246.327 | 99,3 % | 2,3 % | 182 |
| `20. 9062_M-ACB1----304.1` (doc 22) | HVAC | 105.127 | 89,3 % | 20,9 % | 458 |
| `H1_KS.pdf` (doc 43, xoay 270) | HVAC | 370.668 | 65,5 % | 25,4 % | 2.147 |
| `2D.pdf` (doc 51) | HVAC | 38.798 | 77,6 % | 42,3 % | 381 |

Shape trộn trên doc 62 phần lớn là nét chữ (`TAN THANH - FF- TEXT` 1.848) và kiến trúc đè lên ống: nhãn nguyên shape (`other`) là
đúng với chúng. 622 shape trộn trên chính layer ống `TAN THANH - FF` chưa xem.

### Cần user quyết (đừng tự quyết)

1. **Năm PDF có hai GT khác nhau trên cùng trang:** `333.pdf` (**đã chọn doc000153_p0001_gt103, user 2026-11-03**; khoá `6070d055f03f29e55842ac71cf6289c8cedd9fefa55f3db03b1819b5a8c310fb:1`, build lại fold phải ghi lại vào `duplicate_choice`), `NOBU [23].pdf` (26 / 45),
   `NOBU [24].pdf` (25 / 44), `MB TH4.pdf` (23 / 56), `2. TAHK_HAM-H-06.pdf` (54 / 55). User chọn bản dùng.
2. **GT phải phủ đủ cả trang** thì quy tắc "còn lại là other" mới đúng. Báo cáo QA liệt kê nét `other` giống ống để user xác nhận.
3. **Trang không phải mặt bằng làm mẫu âm** (sơ đồ nguyên lý, chi tiết, chú thích): hiện mọi trang GT đều là mặt bằng. Không có
   mẫu âm thì model sẽ đánh dấu ống của sơ đồ nguyên lý. User chọn trang và xác nhận "toàn bộ other".
4. **Chia fold theo PDF/dự án:** user 2026-11-11 đã cho agent tự chia train/val/test theo mục 0. Đóng băng manifest trước run; không rò tile/trang/bản trùng qua split, không chọn lại split theo điểm.
5. Ống nước HVAC có vào phạm vi không (mặc định không).
6. ~~Remote Git~~: **đã có** https://github.com/Nguyenchitrai62/OpenStroke (user, 2026-10-20). Tên package cuối cùng vẫn chờ
   (tên làm việc: OpenStroke).

## 4. Metric

**Mục tiêu (user, cập nhật 2026-11-02; thay cho "phải vượt" của 2026-10-21): kết quả cuối của từng hệ xấp xỉ pipeline AI_Takeoff hiện tại trên cùng trang, và tổng quát, chịu lỗi tốt hơn. Trang thuộc hệ nào đã biết trước khi infer; hậu kỳ được làm mạnh tuỳ ý; chỉ tách 2 model khi thực sự cần.** Mức pipeline theo thước đo của model: `research/probes/pipeline_baseline.py` (sổ cái E1.2: dev 0,947, FIRE 0,938, HVAC
0,959). Mọi kết quả phải báo cạnh số pipeline. Chịu lỗi (user, 2026-11-02): trên bản vẽ lạ vẫn bắt được tương đối, không sập cả trang vì chọn sai layer; đo bằng recall thấp nhất theo trang trên PDF chưa thấy (F49). Lưu ý F29: 71 % object GT sinh từ output AI, nên số của pipeline là lạc quan.
Lưu ý F45: số pipeline đã qua logic hậu kỳ của AI_Takeoff; số mặt nạ của model thì chưa, phải ghi rõ khi đặt cạnh nhau.

- **Model:** recall / precision / F2 của nhãn `true` **theo chiều dài**, cộng tổng (micro) trên toàn bộ trang val của mọi fold.
  Ưu tiên recall: nét model bỏ thì logic hậu kỳ không lấy lại được.
- **Sản phẩm (giai đoạn sau, trong AI_Takeoff):** F2 của pipeline khi cắm mặt nạ vào, so với cascade hiện tại trên cùng trang.
  Ngưỡng của model chọn theo F2 pipeline, không theo accuracy.
- Báo cáo theo trang để thấy trang sập; thêm chốt "tỷ lệ nét `true` của trang lệch hẳn khỏi khoảng bình thường".

## 5. Baseline phải có trước model

1. **Trần của cách chọn theo layer:** với nhãn GT, chọn tập layer tối ưu cho từng trang và đo recall/precision theo chiều dài. Cho
   biết lọc theo layer tốt nhất có thể là bao nhiêu, và trang nào (không có layer thật, như doc 35) không cứu được bằng layer.
2. **Cascade hiện tại:** layer AI_Takeoff đã chọn trong run artifacts (`BE/data/runs/job-NNNNNN/`), đo bằng cùng metric.
3. **Model cây** (gradient boosting) trên đặc trưng tay của shape: độ dày, màu, fill, độ dài, hướng, thống kê của layer, mật độ lân
   cận. Nếu nó đã gần bằng transformer thì phần kiến trúc chưa đáng tiền.

## 6. Hướng kiến trúc (tóm tắt, chi tiết trong thẻ version)

- Token = một shape: loại item, điểm lấy mẫu dọc nét (gồm bezier), độ dày, màu nét/fill, `closePath`, `seqno`, id layer (chỉ để
  gộp nhóm, không có nghĩa xuyên bản vẽ), kích thước. Thêm token text (span chữ + bbox) nếu PDF có chữ nhúng.
- 39k–812k token mỗi trang: bắt buộc tile + attention thưa (window / serialization kiểu Point Transformer V3, hoặc kNN).
- Gộp theo layer: `LayerPool` của OpenOBB (H16, ý tưởng SymPoint-V2), mean + max theo layer trả về từng token, zero-init.
- Tuỳ chọn: đặc trưng ảnh lấy mẫu tại vị trí nét (họ VecFormer / CADTransformer; OpenOBB `vector.py` có cách splat ngược lại).
- Head nhị phân, loss có trọng số theo lớp hoặc chiều dài (FIRE chỉ 2–7 % shape là `true`).
- Thí nghiệm tokenize về sau (đổi đúng một biến): ghép các shape liền nhau theo `seqno`, cùng style và nối đầu-cuối thành một token.
  Phải đo độ thuần nhãn trước khi dùng.
- Mã tham khảo trong OpenOBB: `openobb/models/vector.py` (H7 VectorBranch, H16 LayerPool, H17 MemberHead),
  `tools/pdf_vectors.py`, `openobb/data/vectors.py`. Kết quả cũ trên FloorPlanCAD: nhánh vector +2,51 mAP50:95; bỏ vector thì cửa
  đơn −6,8, bay-window −11,4 (sổ cái OpenOBB F7, c1 so với c4).

## 7. Quy trình nghiên cứu (kế thừa OpenOBB)

- Sổ cái `research/LEDGER.md`: mọi thí nghiệm, phát hiện, lỗi, hướng bị bác bỏ, có số. `research/HYPOTHESES.md` ghi giả thuyết,
  **biến duy nhất** được đổi và tiêu chí đạt/bác bỏ **trước khi chạy**.
- Mỗi thí nghiệm có baseline cùng điều kiện. Không claim khi chưa có số. Không nới tiêu chí sau khi có số.
- Mỗi version kiến trúc có thẻ `docs/OPENSTROKE<N>.md`: bằng chứng → cơ chế → kỳ vọng ghi trước → điều chứng minh sai → lệnh → kết quả thật (như OpenOBB).
  **Kết quả thật chỉ lấy từ log các lần train** (user, 2026-11-02): không chạy suy luận hay chấm điểm dài trên CPU chỉ để điền thẻ / README; thiếu số thì để trống, bản nghiên cứu sau sẽ có.
- Phần mới zero-init trên bản trước, có test "bắt đầu đúng bằng bản trước".
- GPU: không có GPU local. Train trên Colab như OpenOBB (`NEW_architecture/docs/COLAB.md`, `tools/cx.py`, `tools/job.py`); copy
  và chỉnh công cụ sang repo này thay vì gọi chéo. Torch CPU trên máy này phải chạy 1 luồng (`OMP_NUM_THREADS=1`).
- License: chỉ thành phần MIT / Apache-2.0 / BSD; không code / weights Ultralytics; không import PyMuPDF trong package.
- Secrets: không in, không commit, không đưa vào manifest.

## 8. Trạng thái và bước tiếp theo

- [x] Kế hoạch, phạm vi, quy tắc nhãn, kiểm toạ độ (2026-10-20).
- [x] **E0 dataset (2026-10-20):** `openstroke/` (sources → geometry → labels → build), 41 bản GT / 36 trang vật lý đạt chốt
  toạ độ, `datasets/e0/*.npz` + `manifest.json` (schema `openstroke.e0.v1`), QA `research/E0_QA.md`, sổ cái F1–F7.
  Lệnh: `py -3.12 -m openstroke build-e0` rồi `qa-e0` (Python 3.12 hệ thống có numpy / shapely / torch CPU; không cần venv
  AI_Takeoff, không ghi gì vào AI_Takeoff).
- [ ] **User quyết mục 3** (đã hỏi 2026-10-20): cặp trùng (`duplicate_choice`), fold (`datasets/e0/folds_proposal.json`,
  `status: proposal`), mẫu âm, ống nước HVAC, GT phủ đủ trang cho các trang F4, remote Git.
- [x] E1.1 trần chọn layer (local, fold đề xuất, 31 trang không trùng): F2 micro 0,732 (R 0,875 P 0,443); doc 35 / 36 không layer
  0,305 / 0,147. Lệnh `py -3.12 -m openstroke baseline-layer`.
- [x] E2 model v1 hạt giống A, 5 fold (log user, trainer cũ): micro F2 0,714 (R 0,783 P 0,529), dưới trần layer 0,732; H3 bác bỏ;
  fold 4 0,599. Phân tích: sổ cái F11–F14, probe `research/probes/style_probe.py`.
- [ ] E1.3 cây (+ hạt giống B của v1 nếu cần) (thẻ `docs/OPENSTROKE1.md`, tiêu chí `research/HYPOTHESES.md` H1–H5): code + test xong, chờ user train
  trên Colab bằng `colab/OpenStroke_train_quick.ipynb` (khuôn `OpenOBB_train_quick.ipynb`): notebook cài code từ GitHub (`pip install git+https://github.com/Nguyenchitrai62/OpenStroke.git`),
  data từ `datasets/openstroke_e0_colab.zip` trên Drive (`py -3.12 -m openstroke pack`, chỉ data). **Push trước khi bảo user
  train**: Colab chạy đúng bản trên `main`. Notebook sinh bởi `tools/make_notebook.py`. **Không train trên CPU local** (user, 2026-10-20): chỉ chạy test.
- [ ] **E3 model v2** (`docs/OPENSTROKE2.md`, H6–H10): U-Net transformer kiểu PTv3 trên shape, cửa sổ 65536, khung train
  `openstroke/engine/` (kiểu YOLO / OpenOBB: EMA, warmup + cosine `lr0`/`lrf`, AMP bf16, resume, patience, results.csv/png, TTA).
  Code + test xong; chờ user chạy `openstroke bench` rồi ba hạt giống A / C / B trên Colab (thứ tự đó) và GBDT một lần (ô 6 notebook).
- [ ] **E4 PLUMBING** (`research/HYPOTHESES.md` H12–H14): dataset `datasets/e1` (FIRE + HVAC + 195 trang PLUMBING CTN), fold
  `datasets/e1/folds_plumbing.json` (fold 5 = cả dự án CTN), payload thiếu tạo bằng `tools/make_payloads.py` (venv AI_Takeoff, ghi vào
  `datasets/payloads/`). **Đã build** (236 / 236 trang đạt, 41 bản FIRE / HVAC trùng nhãn e0; sổ cái F16), zip
  `datasets/openstroke_e1_colab.zip`. Chờ user upload zip lên Drive và chạy **PM → PMN → P** (ô 5b notebook) sau khi A xong.
  PMN thêm `layer_names=true` (H15, sổ cái F19).
- [x] Quy tắc nhãn HVAC v2 (user duyệt): dataset **`datasets/e2`** (236 / 236 trang, FIRE / PLUMBING trùng e1, HVAC bỏ 14,9 % chiều
  dài true), zip `datasets/openstroke_e2_colab.zip`. **Mọi run từ nay trên e2**, thứ tự A2 → PMN → PM → P (notebook ô 5).
- [x] **App thử model** (`app/streamlit_app.py`, `streamlit run app/streamlit_app.py`): thả PDF → `tools/extract_payload.py` (venv
  AI_Takeoff, `pdf_etl`) → `openstroke/infer.py` (`Predictor`: cùng mảng / đặc trưng như trang train) → viewer `app/viewer/index.html`
  (ngưỡng, tô theo xác suất, bấm nét, tải mask JSON chỉ số shape). Đổi model: sửa `MODEL_PATH` hoặc gõ trong panel.
- [ ] **E5 / OpenStroke3** (`docs/OPENSTROKE3.md`, `research/HYPOTHESES.md` E5): tập dev cố định `datasets/e2/folds_dev.json`
  (`tools/make_dev_folds.py`, `fold=0`, 8 trang) để thử nhanh; `relations=2` = truyền thông tin dọc đồ thị nối của nét
  (`openstroke/graph.py`, `openstroke build-graph`, đồ thị g3 nằm trong zip). Zip `datasets/openstroke_e2_colab.zip` (504 MB: npz +
  236 đồ thị + `folds.json` / `folds_plumbing.json` / `folds_dev.json`). Chờ user upload lại zip và chạy D-PMN → D-V3 → D-V3G (ô 5).
- [ ] **E6 / OpenStroke4** (`docs/OPENSTROKE4.md`): tầng 0 trộn theo đồ thị nối (`GraphMixer`), tầng 1 chỉ conv, attention ở tầng 2–4
  (LitePT); `gpu_batch` (batch dựng trên GPU, F24); embedding std 0,02 (F26). Mốc D0 (v2 sạch, dev) F2 0,575. Chờ user chạy v4 trên dev.
- [x] E1.2 pipeline hiện tại (`research/probes/pipeline_baseline.py`): dev F2 0,947 (model tốt nhất 0,585). F29.
- [ ] **E8 nhãn giả từ pipeline** (user chọn 2026-10-21; `research/HYPOTHESES.md` E8, H21–H22): dataset `datasets/e3` (e2 + 166 trang
  nhãn giả, sổ cái F30), fold `folds_dev_pseudo.json`. **Xong (agent tự chạy trên Colab CLI, 25,8 CU):** E8a 0,653, E8b 0,622, E10
  (+PLUMBING) 0,644, E11 (15 ep) 0,662, E12 (`layer_names`) bác bỏ; hậu kỳ `graph` (`research/probes/postproc_probe.py`) luôn ≥ model,
  tốt nhất **E11 + `graph` 0,695** (pipeline 0,947). Sổ cái F32: bước kế là thêm trang nhãn giả FIRE / HVAC.
- [x] **E13–E21 (agent, 2026-10-22, 52,6 CU)**: lô một biến trên E11 (group_context, restyle 1,0, openstroke3, model nhỏ, seed) đều trong
  nhiễu hoặc kém; **E19 tiền huấn luyện che nét** (`pretrain=0.4`, `openstroke build-unlabeled`, `tools/make_unlabeled.py`: 429 trang FIRE
  chưa nhãn từ `_TONG_HOP_BAN_VE_TRAINING/FIRE`, dataset `datasets/e4`, fold `folds_pretrain.json` — **không bao giờ dùng cho run có giám
  sát**) +0,024: model 0,678–0,691, model + hậu kỳ `style` **0,720** (pipeline 0,947). Checkpoint tiền huấn luyện: `runs_colab/e19p/fold0/best.pt`
  (local, gitignored). Sổ cái F32–F33.
- [x] **E24 model hai đầu (layer + nét), 5 fold** (`layer_head=true`, `folds_cv_pseudo.json`, fold −1 = chỉ train): chọn layer 0,799 so với
  bộ chọn ảnh của AI_Takeoff 0,790 (cùng độ thuần), sập ở trang khác; **hợp hai bộ chọn 0,841, không trang nào sập** (F35). F2 nét 5 fold
  0,751 (pipeline ~0,94–0,96). Probe: `research/probes/layer_probe.py`, `layer_cv_probe.py`. Bước kế đề xuất: thử trong AI_Takeoff
  "layer pipeline ∪ layer model" trước line model, đo F2 cuối của pipeline.
- [x] **E26 tiền huấn luyện sạch + hai đầu, 5 fold**: F2 nét 0,781 (E24 0,751), chọn layer 0,813 ở thuần 0,508, 1 trang sập (pipeline
  0,790, 3 trang); hợp pipeline ∪ model 0,850, 0 trang sập (F35, F36). **Cấu hình tốt nhất hiện tại** cho hướng "một model chọn layer
  + nét": khởi tạo `runs_colab/e26p/fold0/best.pt`, `layer_head=true`, 15 ep. E27 (tên layer trong đầu layer) bác bỏ.
- [x] **E28 ảnh + vector** (`image_branch=true`, `openstroke/models/image_branch.py`): cửa sổ vẽ ra ảnh từ chính vector, ResNet18 pretrained,
  đặc trưng lấy tại điểm của nét, zero-init; fine-tune từ `e26p`. 5 fold: F2 nét **0,809** (E26 0,781; FIRE 0,735, HVAC 0,837; R 0,891),
  chọn layer 0,858 / 1 trang sập (pipeline 0,790 / 3). **Cấu hình tốt nhất hiện tại** (F37). Pipeline vẫn ~0,94–0,96 ở phân loại nét.
- [x] **Agent tự train trên Colab** (2026-10-21): `tools/colab_run.py start|launch|poll|fetch|stop` (G4, upload zip, cài `main`, log
  `/content/job<i>.log`), `tools/cx.py` (từ OpenOBB). Đăng nhập: user bấm đúp `colab_login.bat` khi token hết hạn. VM có thể bị thu hồi
  giữa chừng (E11 lần 1): chưa ghi checkpoint ra Drive. Luôn `stop` khi xong.
- [x] **Phân tích lỗi E30 + E35 (2026-10-27, 0 CU)**: ghép model, cổng layer, hậu kỳ học theo nhóm kiểu nét (`research/probes/stack_probe.py`)
  đều ≤ +0,005; lỗi mang tính hệ thống (F40). Nét nhỏ không phải nút thắt (< 5 pt chỉ ~15–20 % FP FIRE). **Bước kế có giá trị nhất: nhãn giả
  pipeline cho 109 PDF FIRE chưa nhãn** (`_TONG_HOP_BAN_VE_TRAINING/FIRE`): user chạy FIRE trong AI_Takeoff, agent chạy `tools/refresh_pseudo.py`
  rồi một run 5 fold (~20 CU). Run sau nhớ tải `best.pt` từng fold về (để dùng làm teacher / tái dùng; E30 mất checkpoint).
- [x] **F41 nhãn hình học + E36 / E32 (2026-10-27)**: hậu kỳ chính thức = nét-dọc-nét (`research/probes/relabel_probe.py`), E30 5 fold
  0,818 → **0,837** (FIRE 0,762, HVAC 0,862; pipeline ~0,94–0,96). E36 (`coincide=0.2`) bác bỏ (0,906 so với 0,917 trên fold 1 / 3). E32
  (tiền huấn luyện có ảnh `e32p`, local `runs_colab/e32p/fold0/best.pt`) **qua sàng lọc** fold 4–5 (0,762 so với 0,745) nhưng chưa chạy fold
  1–3 (~12 CU; số dư ~208,5, sàn 200). **Khi có CU: chạy E32 fold 0,1,2** (`launch_e36b.py` làm mẫu, `model=runs/e32p/fold0/best.pt`, cờ
  E30, tải `best.pt` từng fold về), chấm bằng `relabel_probe.py e32` so với 0,837. FP còn lại nằm trong cụm lớn (F42): cần model xếp hạng tốt hơn.
- [x] **E37 / E38 OpenStroke5** (`docs/OPENSTROKE5.md`, H49 / H50; user 2026-10-28: không thêm data, nhãn pipeline không đáng tin, tập trung
  kiến trúc, sàn CU 150): nhánh ảnh thành bộ phân đoạn dày đặc. **E37 `img_fpn=true`** (layer4 + FPN tới stride 4, zero-init, khởi tạo `e32p`,
  cờ E30) 5 fold + hậu kỳ nét-dọc-nét **0,847** (FIRE 0,784, HVAC 0,862 → 0,869; E30 0,837; pipeline ~0,94–0,96). **Cấu hình tốt nhất hiện tại**
  (F43); checkpoint 5 fold local `runs_colab/e37/fold*/best.pt`. E38 (`img_aux=0.5`, loss pixel) bác bỏ (0,708 trên fold 4–5). Best epoch 15 / 15 / 14 / 10 / 14 trên
  15 → ứng viên kế: E37 dài hơn (25 ep), hoặc fine-tune từ `runs_colab/e37` (`model=<thư mục run>`). Số dư 159,8 CU (sàn 150).
- [x] **E40–E42 model + logic HVAC** (F46, F47; `research/probes/logic_hvac_probe.py`, Python của AI_Takeoff, chỉ đọc, `run_detection` không API, 0 CU): 8 trang HVAC tái hiện được pipeline: pipeline 0,939, đối chứng 0,933, E37 chọn layer + nét tự tin **0,925**. 13 trang còn lại, FIRE, detector và symbol chưa đo. Số 0,847 so với ~0,957 lệch giai đoạn, không phải kết luận.
- [ ] **Đang làm, ưu tiên kiến trúc trước, hậu kỳ sau (user 2026-11-02):** HVAC E37 + logic 0,941 so với pipeline 0,956 (F48). FIRE E45 + logic lan theo nét 0,759 so với 0,937, H60 bác bỏ; E46 model chấm lại đường đang chạy. **E47 `mode_input=true` đang chạy** (H62). **Kế: E48 thân HGNetv2-x từ OpenOBB** (H63, `img_backbone=hgnetv2_b5`, `runs_colab/openobb/hgnetv2_b5_wall_color.pt`, sàn CU 10). Sau đó, theo `research/SOTA_VECTOR.md`: vẽ đúng nét thật, đọc ảnh muộn có cổng, chuỗi nét kiểu `dash_chains.py` / `stipple_runs.py`. Nét dài (E39) giảm ưu tiên (F50). Hậu kỳ: bỏ nét xám và nét kích thước như logic cũ. `2.FIRE FIGHTING PLANS`: đã chọn GT `333.pdf`, chưa train lại.
- [ ] **Ứng viên kế, chưa ghi giả thuyết** (F44, từ rà tài liệu v6): E39 tách nét > 100 pt ở bước dữ liệu, gộp xác suất về nét gốc, nhắm recall FIRE nét dài (0,57–0,64). Kế đó: lấy ảnh tại điểm lệch pháp tuyến + max thay vì chỉ mean; cạnh song song cho hậu kỳ HVAC.
- [x] **E51 / E52 hậu kỳ (2026-11-02, 0 CU, F52–F55):** logic chung trong `openstroke/postprocess.py` (thêm lại nét model chắc chắn, nhóm p cao, `tidy`: nối nét cong, bỏ lưới), tham số riêng từng model: **sau mỗi run chạy `openstroke calibrate <run> [--objects <logic_hvac>]`**, ghi `<run>/postprocess.json`, app tự đọc. E37: HVAC 0,951, FIRE 0,813 trên nhãn v2 (pipeline ~0,955 / ~0,937; HVAC tính theo nét, chưa thành object). E48 HGNetv2 bác bỏ (0,699 so với 0,759). Số dư 13,78 CU. **Kế: `layer_drop` khi train cho trang HVAC không layer (F55); nhãn v3 / bỏ lưới khi train lại (F51, F54); FIRE còn cách pipeline xa, doc151 / doc162 sập.**
- [x] **E53 nhãn v3 (2026-11-03, 0 CU, F56, F57):** `openstroke relabel-v3 datasets/e3 datasets/e5`; `openstroke calibrate <run> --data datasets/e5 --objects <logic_hvac>`. App dùng quy tắc v3 cho object của logic. Trên v3: HVAC E37 0,913 so với pipeline 0,960; FIRE 0,804 so với 0,931. E37 vẫn train trên v2. **Kế: train lại trên `datasets/e5` (cần tạo zip bằng `openstroke pack`, số dư 13,78 CU chỉ đủ khoảng 2 fold), rồi mới bật lại `sure`.** Chờ user chọn GT cho 5 PDF hai bản.
- [x] **E54 E37 train trên nhãn v3, `fold=3,4` (2026-11-03, ~10 CU, F58):** thô 0,564 → 0,740; sau hậu kỳ 0,818 → 0,820 (pipeline 0,903), FIRE không đổi. Checkpoint local `runs_colab/e54/fold{3,4}/best.pt`. Số dư 3,83 CU. **Kế: user chọn GT `333.pdf` trước (doc151 R 0,00); FIRE là chỗ cách pipeline xa nhất, không phải nhãn; thêm CU mới chạy 3 fold còn lại.** Zip: `datasets/openstroke_e5fh_colab.zip`, lệnh mẫu `runs_colab/launch_e54.py`.
- [x] **GT `333.pdf` (2026-11-03, 0 CU, F59):** user chọn bản B, `duplicate_choice` có trong `datasets/e5/folds*.json` và zip e5. Trang ở fold 3, doc151 ở fold 4. Chưa train lại (3,83 CU). **Kế: sửa nhãn FIRE v3 cho ký hiệu nhỏ (F59: 4 trang có ~45 % chiều dài `true` từ shape nhỏ gọn) trước lần train sau; 4 PDF hai bản còn lại là HVAC, trang so sánh `research/probes/gt_versions_view.py` mới hỗ trợ `Line`.**
- [x] **E55 nhãn và hậu kỳ, 0 CU (2026-11-03, F60–F63, H71–H73):** nhãn `datasets/e6`, zip `datasets/openstroke_e6fh_colab.zip`. FIRE `postprocess.fire_final` (app đã dùng): E37 0,877, E54 0,960 trên 5 trang (pipeline 0,917 / 0,778). HVAC không đổi: E37 0,906 (pipeline 0,959). Pipeline + model làm chốt chống sập: 0,965 trên 21 trang không tính Y1, chỉ một trang kiểm được chốt. Y1_10-20: user báo đang lỗi, bỏ khỏi so sánh pipeline, GT vẫn giữ để train. **Kế: `docs/OPENSTROKE6.md`, E56 train lại trên `e6` (~25 CU, số dư 3,83).**
- [ ] **OpenStroke6 (`docs/OPENSTROKE6.md`, H74–H76):** thẻ xong, user sẽ train sau khi có CU. E56 chạy được với code hiện tại (lệnh trong thẻ, cần push `main`, zip `datasets/openstroke_e6fh_colab.zip`, `e32p`). E57 trở đi chưa có code: tầng nhóm nhìn ảnh riêng từng nhóm trên toàn trang, dùng trong hậu kỳ trước (E58). `run_app.bat` đang dùng E54 fold 3.
- [ ] **E62 / OpenStroke7 HVAC ra thẳng object (`docs/OPENSTROKE7.md`, H77; user 2026-11-06, sàn 550 CU):** `openstroke/objects.py` (gán, dựng, chấm object), `obj_head`, `openstroke build-objects` → `datasets/e7`. Trần dựng object 0,997 với tâm đúng, 0,690 với tâm lệch ±5 pt; pipeline 0,871. 10 trang Y1 cũ mất GT (thay bằng doc214); doc214 và doc211 chưa vào dataset.
- [ ] **Hai version HVAC không layer (2026-11-06, F66, F67, H78–H80, sàn 100 CU):** bài toán: PDF vector không layer → object HVAC + lệnh vẽ của nó, hậu kỳ tối thiểu. A: E62nl (`datasets/e7nl`, `fold=3,4`). B: E63 (OpenOBB24 trên ảnh vẽ từ vector, mốc) và E64 (OpenOBB25: vector vào, `members` ra), dữ liệu `tools/make_obb_dataset.py` → `datasets/obb_hvac3`. Chấm: `research/probes/objects_model_probe.py` (A), `obb_score_probe.py` (B); mốc pipeline 7 trang F1 object 0,858.
- [ ] **HVAC không layer, detector ra thẳng object (2026-11-07, F70–F73, H81–H85, sàn 450 CU):** user: chỉ dùng data AI_Takeoff để nghiên cứu kiến trúc, gắn nhãn thêm sau. Sửa lỗi vẽ (`make_obb_dataset.render`: vùng tô có lỗ, 22 / 51 trang đen): E68a 0,449 → 0,564. **Tốt nhất: E69** (OpenOBB25 tinh chỉnh từ E68a, `runs_colab/e69/best.pt`, dữ liệu `datasets/obb_hvac7`) F1 object 0,579 với quy tắc gắn nét, 0,508 với nét model tự trả; pipeline có layer 0,858. Bác bỏ: xoay / lật, chữ PDF (`tools/page_text.py`, `--text`), 2 px / pt, ngưỡng theo lớp, ghép run. Nút thắt: bỏ sót và xếp hạng điểm, lớp hiếm; cần thêm GT. Hướng thầy gán nhãn kho PDF ngoài (`tools/hvac_corpus.py`, `teacher_*.py`) dừng theo user. Script chờ VM: `runs_colab/wait_file.py VM HOURS REMOTE=LOCAL ...` (tải `best.pt` trước khi dừng VM).
- [ ] Sau đó: đường cắm mặt nạ vào AI_Takeoff (mức thô: mặt nạ → `layers_by_page`; mức đầy đủ: lọc shape trước SDK và tắt crop,
  cần kiểm `Extract_FIRE` có đọc lại PDF theo OCG khi render ảnh layer không). Việc đó làm trong AI_Takeoff theo luật của nó,
  không trong repo này.

- [ ] **OpenStroke11 / E86–E89 (H101–H104, F84–F85):** cổng HVAC trước k-NN, loss cạnh âm khó, phân lớp cấp object và tile 1× + 0,5×. Lệnh đối chứng trong docs/OPENSTROKE11.md. Chờ chạy GPU và F2 object.

- [ ] **OpenStroke12 (2026-11-11, F90, H105–H106):** user yêu cầu loss hướng F2 và vector không layer gồm run_app.bat. Cơ chế graph_unified dùng một xác suất HVAC train/infer, graph_f2 thêm soft-F2 chiều dài; từ E85, đối chứng E90c → E90 → E91 cùng data/seed/lịch. Best/patience theo F2 object toàn trang; checkpoint/strip/app/API giữ ngưỡng. Launcher vector-only. Thẻ docs/OPENSTROKE12.md, notebook colab/OpenStroke12_E91.ipynb; chưa train GPU.

- [x] **Protocol vector riêng (2026-11-11, F91):** user chốt đánh giá riêng cho vector. Auto v25 dùng F2 object theo chiều dài nét chung, cùng lớp; graph/members theo output của model. Không chạy tile/box validation mặc định, không final sweep/chấm lại best; CLI/API val cùng protocol. CSV/console riêng; box_diagnostics=True chỉ chẩn đoán. docs/VECTOR_EVALUATION.md.

- [x] **Dọn workflow v12 (2026-11-11, F92–F93):** bỏ pack bắt buộc, dùng GT dataset; bỏ detector-step warning, console dài, ảnh debug hộp, PNG lặp và JSON trùng. App bỏ NPZ/nhãn legacy, import layer không dùng, fallback v9, tùy chọn FIRE/PLUMBING/TTA giả. Protocol metadata và resume re-score khi đổi nguồn GT. Notebook chỉ cần dataset ZIP + E85. docs/VECTOR_EVALUATION.md. Chưa train GPU/native accuracy.

- [x] **P1 training runtime (2026-11-11, F94):** user ưu tiên train, giữ kiến trúc/accuracy. Bucket token padding trong batch, giảm GPU sync loss/console, cache decode vector riêng trước augment, pinned buffer và timing. 60 test OBB pass/2 skip. Chưa đo GPU. docs/TRAINING_PERFORMANCE.md. Val/infer prototypes chưa phát hành.

- [ ] **V15 / ưu tiên mới 2026-11-11:** GT-only; được tự chia train/val/test và augment có nhãn đồng bộ. Mục tiêu F2 object >=0,80 giữ ngoài train trước thêm data. Manifest HVAC7 cũ: train18GT/2746object +25pseudo; val8GT/2679rawobject. Không dùng 25pseudo cho lịch v15 GT-only; kiểm kê GT hiện có và đóng băng split mới trước run.

- [ ] **V15 instance decoder / F98 / H112–H114:** code/CLI/notebookGT-only đã có; maskprimitive cấpobject, Hungarianmatching, querytựdo; pilot10/20 giữlịch50, chưaGPU. MụcđíchđạtF2object>=0,80 trước thêmdata. Xem docs/OPENSTROKE15.md.

- [ ] **OpenStroke28 / E114–E115 (2026-11-13, H129, F139–F142):** user chốt hướng: model chỉ chọn nét cần bóc (nhận lệnh vẽ, màu, độ dày, ảnh; không đọc layer), logic HVAC AI_Takeoff dựng object trên layer thật, hậu kỳ lọc thừa. Mốc val GT hvac10b: E37 mặt nạ + logic 0,865, pipeline 0,872; box detector E111 0,64. Dataset `datasets/e8` (zip 710 MB), cờ `no_layers`, `viewer_share`, thẻ `docs/OPENSTROKE28.md`. Chưa train.

- [ ] **OpenStroke28 hậu kỳ riêng / điểm raw mọi trang (2026-11-16, F148–F150):**
  - Hậu kỳ vùng khép kín (`openstroke/hvac_faces.py`): Viewer 0,56 so với logic 0,24, GT5 0,75 so với 0,871.
  - `openstroke scores` → `all_scores.npz` trên mọi trang; gói chấm `datasets/score_pack_e8_all`.
  - `openstroke scores` mặc định chỉ chạy 24 trang GT; E114 đã chạy ở máy (CPU, TTA ×1).
  - F151: hậu kỳ mặc định của app = logic layer_1 + luật hình dạng + vùng khép kín (`models/hvac_faces.joblib` từ `tools/fit_hvac_faces.py`).
    F2 object: GT val 0,882, Viewer 0,593, 8 trang train chừa tài liệu 0,819.

- [ ] **OpenStroke29 / E116 (2026-11-16, H130, F160–F161):** đầu lớp từng nét trên E114, dataset e9 (`tools/make_e9.py`, zip `datasets/openstroke_e9_data.zip`), hậu kỳ đặt tên khối kín bằng phiếu lớp của nét viền. Thẻ `docs/OPENSTROKE29.md`. E116 xong: H130 bác bỏ (phiếu lớp GT5 0,608 / Viewer 0,543 so với bộ phân loại hình dạng 0,722 / 0,511; F162).

- [x] **CLI train kiểu OpenOBB (2026-11-16, user):** `model=openstroke-v1` (preset kiến trúc E114; từ 2026-11-17 tên theo version nghiên cứu: `openstroke28` E114, `openstroke29` E117, `openstroke30` E120, lưu ở `config.arch`; `openstroke-v1/-v2` là bí danh); `model=<.pt>` đọc kiến trúc + công thức train từ checkpoint (dòng `start` trong log), lệnh chỉ cần `data model epochs project name` + cờ thí nghiệm; cache mặc định cạnh dataset.

- [x] **Phát hành 0.30.0 (2026-11-17, user):** `python tools/push_all.py` như OpenOBB: GitHub `main` + tag `vX.Y.Z`, rồi bản sản phẩm lên GitLab
  `https://git.anybim.vn/CxDP/worker/modules/openanything/hicasstroke` (đổi tên `hicasstroke`, thẻ HICASSTROKE28–30, bỏ `openstroke/obb`, test trên
  bản sao, chặn rò tên). Version `0.<kiến trúc mới nhất>.<patch>`; kiến trúc mới thì `--minor`. **`research/*.md` (sổ cái, giả thuyết, ghi chú) lên GitHub từ 2026-11-23 (user); probe, json, txt vẫn chỉ ở máy;
  GitLab sản phẩm không có `research/`.** Checkpoint của cả hai bản nạp chéo được (`models.canonical_arch`).

- [ ] **OpenStroke31 / E122 (2026-11-18, H136, F175):** gom object bằng đầu "cùng object": loss cân bằng cặp nét đúng cùng / khác object (`edge_pairs=true`), mạng như openstroke30. Probe F175: cạnh oracle 0,984, gom chạm + lớp đúng 0,909, cạnh E121 0,912 (GT5). Thẻ `docs/OPENSTROKE31.md`, chấm bằng `research/probes/edge_group_probe.py`. **E122 xong, H136 đạt (F176–F177):** F2 nét 0,850; nét GT + lớp + cạnh 0,962 / 0,925, nét model + lớp + cạnh 0,881 / 0,744, nét model chỉ cạnh 0,820 / 0,712 (E121 0,718 / 0,669). Hậu kỳ dùng cạnh (F178): F2 object rule_nl mặc định 0,835 / 0,532 (E120 0,827 / 0,544), trong nhiễu; gộp / gom / lọc theo cạnh không tăng. App giữ E120. Kế: đặc trưng cạnh vào bộ phân loại khối, học trên trang GT train (cần `openstroke scores` E122 trên GPU).

- [ ] **OpenStroke32 / E123 (2026-11-18, H137, F181–F183):** tổng quát hóa. Model thuộc trang train (F2 nét 0,993) so với trang GT lạ 0,933, lệch ở P (bắt thừa nét cùng kiểu ống), không phải kiểu nét. Augment trộn trang train: E123 đổi vùng quanh object GT (`paste=0.5`), E124 nét other trang này + nét true trang khác (`paste_mode=fg`, ý user), chạy song song; mạng như openstroke31. Luật khối nối hậu kỳ bác bỏ (F181). Thẻ `docs/OPENSTROKE32.md`. **Xong (F184–F185):** E123 F2 object 0,833 / 0,550 (H137 vùng xám), E124 0,824 / 0,552 (H138 bác bỏ; E122 0,835 / 0,532): chỉ giúp Viewer; rò qua đặc trưng phụ thuộc trang.

- [ ] **OpenStroke33 / E125–E126 (2026-11-18, H139–H140, F185):** đầu vào chỉ còn lệnh vẽ, màu, độ dày, tô / nét (`feature_drop=strict`, user 2026-11-19) rồi trộn trang (`paste_mode=both`) không rò. Sửa lỗi `feature_drop` bị bỏ qua khi train từ checkpoint. Thẻ `docs/OPENSTROKE33.md`. **Log E125 / E126 (F190):** F2 nét 0,844 / 0,834 (E122 0,850), P trang GT giảm 0,04 / 0,08; H139 không bác bỏ theo nét nhưng không đạt, H140 nghiêng bác bỏ; F2 object (F192) hậu kỳ đầy đủ 0,826 / 0,522 và 0,811 / 0,530 (E122 0,835 / 0,532), chỉ model 0,770 / 0,747 GT (E122 0,810): H139 trung tính nhưng kém mọi số, H140 vùng xám; giữ E122.

- [ ] **OpenStroke34 / E127 (2026-11-19, H141, F186–F187, F189):** đầu object trên mảnh nét (cắt tại góc / chỗ chạm đầu mút, `openstroke/pieces.py`), cạnh chạm + đối diện, 3 vòng lan độ tin cậy (ý user); dataset e12 (`tools/make_e12.py`, zip 828 MB). Trang val dựng từ nét E122 chọn, không từ nhãn (F189); trần cạnh đúng 0,974 / 0,943, gom theo lớp đúng 0,842 / 0,741. Khởi tạo từ E122 (F192). **E127 (F193):** H141 bác bỏ, object theo mảnh GT 0,545 ở epoch 10 (best.pt giữ nhầm epoch 1: 0,374); gom theo nét 0,750–0,793. **E127b (F194):** mảnh 0,563 / 0,500, bác bỏ lần hai; chẩn đoán: lớp (+0,15 khi dùng nhãn), mảnh ống (+0,08 / +0,14), cạnh (+0,11 / +0,24) đều yếu. Kế: tách tiếp từ val_scores E127b (0 GPU) trước version mới. Bản 0.34.0. Thẻ `docs/OPENSTROKE34.md`. Chưa train.

- [ ] **Bộ FIRE `datasets/fire1` (2026-11-19, F187):** 11 trang GT FIRE (thư mục trai_nc / FIRE), cùng định dạng e11 + `fcls`; `oinst` = Line GT của nét (`objects.assign_lines`), `ocls` = 0 (đầu lớp HVAC không có lớp FIRE). Split theo dự án: val 4 trang (doc149, doc162, doc163, doc164), train 7. Viewer FIRE không dùng được (ảnh JPG, không vector, cùng dự án doc163). Zip `datasets/openstroke_fire1_data.zip`, `tools/make_fire_dataset.py`. Chưa train; train chung với e11 cần ghép `folds.json` (merge-data không ghép).

- [ ] **Bộ nét mảnh `datasets/thin1` (2026-11-19, F188; user: FIRE = nét mảnh chung):** FIRE GT 11 + PLUMBING GT 104 (AI_Takeoff folder PLUMBING) + Viewer PLUMBING #38 250 trang `completed` = 365 trang; val = val FIRE + 4 nhóm PDF CTN (8 GT + 60 Viewer). Nhãn Viewer phủ 75,8 % ống GT trên trang trùng (thô, ít bắt nhầm 93 %). PLUMBING là một họ dự án CTN. Zip `datasets/openstroke_thin1_data.zip`, `tools/make_thin_dataset.py`. Chưa train; đối chứng fire1 vs thin1 trên val FIRE.

- [ ] **Train nét mảnh EF1 / EF2 (2026-11-23, F213):** giao thức đi kèm dataset (`manifest["protocol"]`: tỉ lệ lấy mẫu theo nhóm, nhóm chọn best.pt), không thừa hưởng `modes` / `viewer_share` từ E114, F2 nét và F2 object theo nhóm `fire:gt` / `plumbing:gt` / `plumbing:viewer`, mốc trước fine-tune. Lệnh chỉ `data model epochs project name`; EF1 fire1 vs EF2 thin1 từ E114, 10 epoch. Lệnh và tiêu chí: `docs/THIN_LINE_TRAINING.md`. Chưa train.

- [x] **H142 / F196 (2026-11-19):** cùng điểm E122, dùng cạnh âm để chặn nối nhầm. F2 object gom nét GT5 0,8097 → 0,8327 (không chấm lớp), khớp thêm 44 object; E120 val chỉ +0,0010. H143 có lệnh đối chứng chấm lớp trên file E127b ở Drive. Xem docs/HVAC_SIGNED_GROUPING.md.

- [ ] **OpenStroke35 / E128 / H144 (2026-11-19)**. Đầu phân lớp và mask trên nhóm mảnh, GT-only 19/5. E128 best epoch 4: đầu mảnh 0,533, đầu nhóm 0,671 với cùng đề xuất và 0,651 khi tự dựng mảnh. H144 đạt pilot. Qua epoch 10 train3 tăng nhưng val giảm. Giữ best và đọc trần recall trong điểm lưu trước khi mở run mới. Xem docs/OPENSTROKE35.md.

- [ ] **E129 / H145**. User chuyển lại hướng chỉ bắt nét rồi hậu kỳ. Fine-tune E114 trên GT, cân bằng theo PDF. E114 local đã ở models/openstroke28.pt. E129 mean PDF F2 0,906 trước fine-tune, tối đa 0,903 sau update. Giữ epoch 0. Chấm cặp Viewer8: 0,768 → 0,752, AP 0,692 → 0,679. Giữ E114. Xem docs/HVAC_STROKE_FINETUNE.md.

- [ ] **OpenStroke36 / E130 / H146**. Hiệu chỉnh xác suất từng nét trên E114 đóng băng bằng cạnh chạm, nối khe và vách song song. E130 best epoch 3, F2 nét GT5 0,910 → 0,914 và worst 0,885 → 0,898. Chấm cặp Viewer8 F2 nét giữ 0,768, AP giảm 0,691 → 0,652. Giữ E114, dừng E130 ở pilot và chờ F2 object. Colab tự chấm cặp ở cuối các run fine-tune nét GT-only. Thẻ docs/OPENSTROKE36.md.

- [ ] **Kiến trúc bắt nét sau E130 / F207–F208.** User yêu cầu tập trung model. Trên Viewer8 của E114 TTA ×8, trần F2 nét của cặp vách tăng 0,072; đủ ngữ cảnh qua cửa sổ tăng 0,003; đường con rời tăng 0,0003. Motif vách + đầu nối đảo chiều train–val ở dải điểm giữa. Giữ E114 làm đối chứng. Theo yêu cầu tiếp theo của user đã triển khai OpenStroke37/E131 cho pilot Colab 10 epoch. Nhánh đọc FPN theo tiếp tuyến và hai phía, zero-init. F209: 10 epoch, mean F2 PDF val tốt nhất vẫn epoch 0 (0,906); Viewer best.pt 0,768 → 0,768. Giữ E114. Thẻ và lệnh ở docs/OPENSTROKE37.md.

- [ ] **E132 / H150.** Cặp nét lỗi cùng kiểu trên GT19 từ điểm E114 do trainer tạo. Giữ kiến trúc E114, thêm loss rank 0,10. Mỗi epoch đo delta macro F2 GT5 ở ngưỡng 0,20. Cuối cell chấm checkpoint đã cập nhật với E114 trên 13 trang, user chỉ cần gửi log. Dùng ZIP e12. F211 bác bỏ H150, GT macro F2 0,9057 → 0,8851 và Viewer micro 0,768 → 0,713, cả 8 trang Viewer giảm. Giữ E114, chưa đo F2 object. Xem docs/HVAC_HARD_PAIRS.md.

- [x] **E133 / H151.** Đổi hạt giống dựng mảnh train sang điểm E122 TTA ×8 ở 0,75 trên GT19, giữ GT5. Pilot bác bỏ H151. F2 object native 0,651 → 0,635 và recall 0,637 → 0,616. Dừng E133, giữ E128 làm đối chứng. Replay ứng viên cố định cho trần mask/lớp lạc quan 0,8267 so với 0,6598 thực đo. Hướng sau là kiểm tra target mask của các nhóm lẫn nét nền nhưng còn đủ nét đúng để sửa. Xem docs/HVAC_MATCHED_PROPOSALS.md.

- [ ] **E134 / H152.** Dùng ZIP e12 và preset OpenStroke35 của E128. Cờ `region_recoverable=true` cho nhóm dự đoán đang gán nền một target lớp/mask nếu chứa ≥50% chiều dài nét GT có thể nhìn thấy của object. Log đếm nhóm được cấp target, tự in chẩn đoán và F2 object native. Gate 10 epoch F2 native ≥0,681 và recall ≥0,637. Chưa có log GPU. Xem docs/HVAC_RECOVERABLE_REGIONS.md.

- [ ] **Dữ liệu Viewer HVAC (2026-11-23, mục 0.13):** chờ mở lại dự án #19 (đang cất, `PROJECT_LOCAL_ARCHIVED`; tài khoản không có quyền
  quản lý) và đội gán nhãn rà lại trang. e12 đã có 171 trang Viewer train / 94 PDF + 8 val (Labels V1, chưa rà); E114–E127 train trên chúng vẫn lệch
  train 0,99 / GT lạ 0,93. Kế hoạch, chốt kiểm và đối chứng: `docs/VIEWER_HVAC_DATA.md`.

- [ ] **OpenStroke38 / E135 / H153 (2026-11-23, ý user: nhìn hình → zoom → đánh nét):** bước 1 kiểm token vector có phải nguồn học thuộc:
  `feature_drop=image_first` (ẩn 37 trường mã hoá CAD, giữ 10 trường hình học; ảnh quyết định), E135a đối chứng / E135b, GT-only, mới, 20 epoch,
  train3 in mỗi epoch, chấm cặp GT5 + Viewer8. **+ H154 / E136 (user: tận dụng OpenOBB phần ảnh):** detector OpenOBB chỉ ảnh GT-only E136d (detector HVAC cũ đều có 25 trang nhãn pipeline), backbone HGNetv2 của nó làm nhánh ảnh, 4 px / pt. Thẻ `docs/OPENSTROKE38.md`. Chưa train.

- [ ] **OpenStroke39 / E137 / H156 (2026-11-23):** tiền huấn luyện che nét trên kho HVAC chưa nhãn `datasets/u1` (272 trang / 36 PDF, chống rò val),
  rồi fine-tune công thức E114 trên e12; so với E114 bằng chấm cặp GT5 + Viewer8. Zip `datasets/openstroke_u1_data.zip` (608 MB). Thẻ
  `docs/OPENSTROKE39.md`. Chưa train.

- [ ] **E138 / H157 và E139 / H158 (2026-11-23, thẻ `docs/OPENSTROKE39.md` §12–13):** E138 gom LayerPool theo `layer_1` (`pool_by=style`) khi không
  layer; E139 tăng cường cắt / gộp nét (`tools/make_split_aug.py`, dữ liệu `e12s` = e12 + 190 bản sao, addon `datasets/openstroke_e12s_addon.zip`
  685 MB). Cả hai fine-tune từ E114, chấm cặp với E114. `tools/visualize_errors.py`: ảnh TP / FP / FN; F218: nhãn Viewer thiếu ống chính và gán cả
  thiết bị, Viewer8 đo lệch. Chưa train.

- [x] **Làm sạch toàn bộ 179 trang Viewer (Pass 1 + Pass 2), kiểm toán 25 trang GT `local/trai_nc/HVAC`, chấm lại E114–E126 → `OpenStroke40` / `datasets/e13_v2` (2026-11-24, F219–F220):**
  - Pass 2 hoàn tất bằng 5 worker song song Gemini 4 Neon (XHigh) trên 34 trang trọng điểm (8 `val8` + 26 train): 176 trang HVAC sạch + 3 loại HYDRAULIC, 71.853 object, 0 pt lệch layer, 0 wipeout trắng, 0 khối gộp `> 2.000 pt`.
  - Kiểm toán toàn bộ 25 trang GT: 22/25 chuẩn vàng, ghi nhận 2 thiếu sót nhỏ trên `Y1_10-20.pdf` (p6/p10), dựng và đưa trang GT mới thứ 25 `doc000183_p0001_gt170` (`2. TAHK [1].pdf`, 98,6 % phủ, 0 rò val) vào train `e13_v2`.
  - Chấm lại 9 model lịch sử `E114–E126` + Oracle (0 GPU, `research/probes/rescore_relabel_v2.py`): `openstroke31` thắng áp đảo — `E122` nét GT5 0,931 / `val8` 0,910, `PureObj(mx)` GT5 **0,833** / `val8` **0,793**; `E123` `PureObj(mx)` **0,800 / 0,803**; `E124` `PureObj(mx)` **0,798 / 0,814**; 6-lớp `E122` (`viewer=True`) GT5 0,825 / `val8` 0,526→**0,613** (nút thắt hậu kỳ là `Chân rẽ` hở đầu R 0,338 và `faces_train5` cũ).
  - Đóng gói `datasets/e13_v2` (201 trang: 188 train = 20 GT + 168 Viewer sạch, 13 val = 5 GT5 + 8 Viewer8 sạch; kèm `folds_gt20.json`) → `datasets/openstroke_e13_v2_data.zip` (721,9 MB), viết thẻ `docs/OPENSTROKE40.md` (H159–H161: E140/E140c/E141/E142). Chờ user chạy Colab và gửi log.

- [ ] **OpenStroke50 / E164–E164c (2026-12-01, F279, H182–H183; user: toàn quyền, ưu tiên tổng quát trên bản vẽ lạ hơn điểm Val, chấp nhận tụt ~0,5–1 %):**
  E163 nhặt 78 % viền ô đỗ xe trên `PDF da ghep (2).pdf` vì F270 (gộp dải tam giác, viết cho PLUMBING) viết lại đầu vào mọi hệ; tắt khi chạy → 0 %.
  Lỗi thứ hai: miệng gió 0875 tăng theo epoch fine-tune nối tiếp (E155 2 pt → E163 3.766 pt), không do khối v49. Sửa: `ribbon_canon` theo từng
  checkpoint (mới mặc định tắt, OpenStroke49 cũ = bật), `ribbon_aug` + `heavy_pen` (augmentation không nhìn nhãn), khởi tạo lại từ E155 12 epoch.
  Đánh giá mù `tools/eval_ood_hvac.py` (+ `--stress ribbon|heavy`). Thẻ `docs/OPENSTROKE50.md`.
  **E164 xong (F281):** Val13 0,949; ống xuất dải tam giác giữ 91 % recall (E155 0 %); ô đỗ xe 1.442 pt (E163 224.498); miệng gió 0875 vẫn
  1.384–3.816 pt (E155 2) → E165 / H184 (`model=openstroke48`) tách nguồn. App dùng E164 `last_deploy.pt`.
  **E164c xong (F282):** Val13 0,952, ô đỗ xe 17 pt, nhưng mù dải tam giác (0 %) và miệng gió 3.134 pt → H182 bác bỏ; `ribbon_aug` giữ,
  `heavy_pen` không giúp (bỏ ở bản sau). App giữ E164 `last`. Chờ E165.

- [ ] **OpenStroke51 / E166–E166b (2026-12-02, F283, H185–H186; user: sửa lỗi nhận được cút/vách nhưng sót thành ống thẳng cùng `layer_1` chạm đầu mút, tuyệt đối không dùng PDF OCG `layer`):**
  Kiểm toán nhân quả trên 4 nhóm dữ liệu (`Val13`, `OOD5`, `1. VME-HH1-TAHK.pdf` p2–p3, ảnh `2.png`/`3.png`/`4.png`) chứng minh 5 nguyên nhân gốc: (1) lệch đầu mút `L/32` (`6,36 pt` trên thành `203 pt`) trong `v48`/`v49`; (2) thiên kiến xác nhận vòng tròn của `LearnedComponentBridgeV49.edge_gate` cắt đứt 81,7% cạnh cùng `layer_1` khi U-Net sót thành (`med=0,102`) và khiến `os49` tụt VME p3 (`13/17 → 7/17`) + nổ miệng gió `0875` (`2 → 1.384–3.816 pt`); (3) pha loãng softmax GAT bởi hatch `kind=4`; (4) exposure bias khi warm-start từ `E155`; (5) thiếu lan truyền belief lặp tách 2 đầu mút cùng `layer_1`. Triển khai **`OpenStroke51`** (`openstroke/models/openstroke51.py`, `+48.667` tham số `+0,28%` trên thân sạch `OpenStroke48`, exact Step-0 parity `<1e-5` đã kiểm trực tiếp trên `E155/fold0/best.pt`, `ribbon_canon=False`, `ribbon_aug=0,25`, `heavy_pen=0,0`, 0 PDF layer): `exact_endpoints_from_pts` + `ImageBranchV51` + `directed_junction_geometry_v51`/`GraphAttentionV51` (10D `geo_l1`) + `Layer1EndpointBlock` (tách End-0/End-1) + `Layer1AffinityNet` (0 confirmation bias, `0,15×l1_affinity_loss`) + `Layer1BeliefRefiner` (`K=6`, `BeliefMasking 0,50`, `0,35×s1`). Thẻ `docs/OPENSTROKE51.md`, test `tests/test_os51.py`. **E166 xong (F287):** Val13 F2 nét 0,9543 (E155 0,9491), 6cls 0,882, object thiếu cạnh 0,105, POLY 0,907 — tốt nhất từ trước; user dùng thực tế tốt hơn rõ; nhưng PDF ghép `bg_FP` 2.066 pt (vạch kẻ ô đỗ xe) chạm tiêu chí bác bỏ → H185 bác bỏ theo tiêu chí ghi trước.

- [ ] **OpenStroke52 / E167 (2026-12-03, F284, H187; user: tự đánh giá v51, sửa / nghiên cứu, chỉ đưa thẻ + code + data + lệnh):** E166 (v51) OOM ở epoch 3:
  thân E155 đã 74,5 GB, các khối mới chạy trên liên kết thêm ~7 GB / batch. Sửa VRAM cho cả v51 / v52: tính lại khi backward (GAT ×4, `topo_diff`,
  khối v51), 11,55 → 3,39 GiB / cửa sổ, cùng toán học (`OPENSTROKE_GRAD_CKPT=0` để tắt). Probe Val13: 10,8–12,1 % object GT thiếu cạnh; cạnh bị
  sót 79 % ngắn, 84–87 % có đầu nét chạm thân / góc nét đã chọn; cổng v51 (cùng `layer_1` ∧ chạm đầu–đầu) chỉ chạm 16–19 %. v52 = v51 + kênh
  cứu theo khe đầu nét mọi kiểu nét (phủ 58–71 %) + che nét ngắn khi train; cùng tham số v51, bước 0 = E155. Hoàn thiện object lý tưởng không
  tăng POLY trên Val13 (hậu kỳ đã khép cạnh ngắn). Thẻ `docs/OPENSTROKE52.md`, test `tests/test_os52.py`. Dữ liệu dùng lại `e13_v7_clean`.
  Chờ user chạy Colab E167 (+ E166r đối chứng).

- [ ] **OpenStroke53 / E168 (2026-12-03, F289, H188; user: version khai thác triệt để data vector):** khối cứu nét v51 / v52 đọc thêm liên kết
  chạm 2,5 pt (bit 16) và thứ tự vẽ ±2 (bit 32); thân giữ đồ thị g3 (`trunk_emask`). Probe: cạnh bị sót nối được tới cạnh đã chọn 63 % (g3) → 81 %
  (gộp). Đồ thị `contact` cache `*.graph.g5c1.npz`. Thẻ `docs/OPENSTROKE53.md`, test `tests/test_os53.py`. Chờ E167 xong rồi user chạy E168 (15 epoch).

- [ ] **OpenStroke54 / E169 (2026-12-03, F291, H189):** v53 + cặp nền–nền trong loss liên kết (`aff_bg_pairs`) + mẫu âm dãy ô đỗ xe
  (`neg_parking` 0,35), nhắm nét thừa lan trên nền ở bản vẽ lạ khi chạy ngưỡng thấp. Thẻ `docs/OPENSTROKE54.md`, test `tests/test_os54.py`.
  User train ngay sau E168 trong cùng phiên Colab.

- [ ] **OpenStroke55 / E170 (2026-12-03, F293, H190):** v54 + attention theo thứ tự vẽ (`seqno`) và gộp chuỗi vẽ cùng kiểu nét trong thân,
  khởi tạo 0. Probe: 81 % object nằm trọn trong một chuỗi nhưng trần F2 nét chỉ +0,009. Phát hiện: refiner v51–v54 tách gradient loss chính
  khỏi thân khi train (`@torch.no_grad()` ở `_apply_belief_masking`), chưa sửa. Thẻ `docs/OPENSTROKE55.md`, test `tests/test_os55.py`. Train sau E169.

- [ ] **OpenStroke56 / E171 (2026-12-03, F296, H191):** v54 + loss đủ cạnh object (soft-min logit các nét của mỗi object GT), nhắm cạnh ngắn
  (recall 0,690 so với cạnh dài 0,957). Thẻ `docs/OPENSTROKE56.md`, test `tests/test_os56.py`. Chưa chạy GPU.

- [ ] **OpenStroke57 / E172 (2026-12-04, F301, H192):** v56 + nối lại gradient thân qua belief refiner (sửa F293, `closure=0,0` + `obj_complete=True` không tính trùng) + nhánh ảnh stride-2 `cad_hi` tại đầu mút thật (`+8.216`) + mở kênh chạm hình kín vào `chan_a` qua khe 2 nửa chu vi đối xứng (174/197 hình kín sót có cạnh chạm nét đã chọn) + ngữ cảnh mẫu CAD lặp đồng dạng `CongruentTemplateContext` (`+21.632`, LOO mean/max + 6D bất biến đối xứng/SO(2), 100 % `0875 EAG` và 93,8 % `ke vach` thuộc mẫu thuần nền). Tổng `+29.848` tham số (`+0,17 %`), CPU `+4,2 %`, bước 0 = E155 `< 1e-5`. Thẻ `docs/OPENSTROKE57.md`, test `tests/test_os57.py`. Checkpoint ep8 (`hvac.pt`) dập sạch `0875 EAG` (`20 → 3 fp`, `EAG=0 pt`) nhưng tụt recall OOD (`VME`, `M-MH`) do che bất đối xứng + `z0 < -4,5`.

- [ ] **OpenStroke58 / E173 (2026-12-04, F302, H193):** v57 + cân bằng gradient thân–refiner theo cửa sổ (`~trig` 100 % dương+âm nối thân, `trig` tách `b0.detach()`) + khử nhiễu biên độ rộng (`fake_neg [-7,5, -0,5]`, `fake_pos [+0,5, +5,5]`, hãm trần mềm `stage1_logit_cal_loss` ngoài `[-5, +5]`) + tách kênh cứu nét theo kiểu nét (`chan_a = same_l1`, `chan_b = ~same_l1`) + live `tpl_loo` trong refiner (`tpl_step Linear(3, 64)` khởi tạo 0, `+256` tham số = `+0,0015 %`, CPU `+4,6 %`, bước 0 = E155 `< 1e-5`). Thẻ `docs/OPENSTROKE58.md`, test `tests/test_os58.py`. Chờ user chạy Colab `E173`.

## 9. Nhật ký

- 2026-12-23: F373–F377 dataset HVAC `e13_v13_missing_labels` (user duyệt, agent quyết ca rõ): thêm 5.708 object thiếu nhãn, đổi lớp 945 nhãn, 0 lệch. Mọi run HVAC dùng bản này. Mốc Val13 mới: E191 0,9413, os62 + hậu kỳ 0,9552. Chờ user chạy E193 (H211).
- 2026-12-22: Hậu kỳ TRAY (phụ kiện thang máng cáp / busway, tác giả phanvantu3924, nhánh GitLab `phu-kien-thang-mang`) đưa vào OpenStroke: `app/phu_kien_app.py`, `phu_kien_thang_mang/`, `_run_tray` trong app, đã thêm vào `ALLOW` của `tools/push_all.py` nên phát hành không ghi đè; từ nay sửa ở OpenStroke rồi phát hành. Chỉ chạy với model phân lớp nét có `cable_tray` / `thang_mang_cap` / `busway`. Chưa có model thang máng để thử và chưa chấm P / R; thử bằng nét lấy theo layer: sót tê loe trên trang vẽ theo item, thang vẽ lưới dày ra nhiều "cần xem" và chậm (khoảng 12 s). Phụ thuộc shapely nâng lên 2.1.
- 2026-12-16: F351 cờ `scores=true` cho `openstroke train` (mặc định tắt): chấm `best.pt` mọi trang ngay sau mỗi fold, cùng file với `openstroke scores`; notebook mẫu, khuôn thẻ, thẻ 64 và quy tắc 0.11 dùng lệnh gộp.
- 2026-12-16: F350 `steps=auto` thành mặc định (một epoch = một lượt phủ trang Train, `steps` không thừa hưởng khi warm-start) + tối ưu không đổi kết quả: ghi checkpoint nền (`engine/async_save.py`), `role_lovasz_batched` bỏ đồng bộ GPU trong loss vai trò v58/v59, dùng lại `torch.unique` trong loss v63/v64, `np.add.at → bincount` khi cộng xác suất lớp lúc Val/infer. Test `tests/test_train_speed_lossless.py`. Chưa đo GPU.
- 2026-12-04: F302 chẩn đoán `E172 ep8 (hvac.pt)` trên 7 trang OOD (`0875 EAG 20 → 3 fp / 0 pt`, thân `Z0_ONLY` thắng đều `E169`, nhưng 91,7–97,5 % nét ống bị sót rơi `z0 < -4,5` ngoài dải `fake_neg` và `0875 EAG` là `0 % same_style` + `100 %` mẫu lặp) → triển khai **`OpenStroke58`** (`v0.58.0`, `H193`, `docs/OPENSTROKE58.md`, `+256` tham số, exact Step-0 parity `< 1e-5` từ `E155`, `tests/test_os58.py` 6/6 pass). Chờ user chạy Colab `E173`.

- 2026-12-04: F301 probe giải phẫu `FULL` / `603` nét sót / `OOD` (`0875 EAG` 100 % và `ke vach` 93,8 % trong mẫu CAD đồng dạng thuần nền; 174/197 hình kín sót bị khóa 0 tin nhắn; hậu kỳ không phải nút thắt) → triển khai **`OpenStroke57`** (`v0.57.0`, `H192`, `docs/OPENSTROKE57.md`, `+29.848` tham số, exact Step-0 parity `< 1e-5` từ `E155`, `tests/test_os57.py` 7/7 pass). Chờ user chạy Colab `E172`.
- 2026-12-04: F300 user chấm A/B mù E169 @0,5 vs E166 @0,7 (87 câu): 32 / 40 / 15, không bên nào thắng chung; 0875 E166 thắng rõ (E169 dựng object trên hộp lưới ở cửa quạt), MB TH4 E169 thắng.
- 2026-12-03: F299 bộ đánh giá sản phẩm (`tools/eval_product.py`: POLY50/75, FULL, bootstrap theo trang) + A/B trên bản vẽ lạ có người chấm (`tools/ood_ab_review.py`); quy trình `docs/PRODUCT_EVALUATION.md`. Val13 không tách được E166–E170 (trong nhiễu); FULL chỉ 0,68–0,71.
- 2026-12-03: F298 E170 (v55, thứ tự vẽ trong thân): H190 bác bỏ (F2 nét 0,953, POLY và OOD object ngang hoặc kém E169); dừng hướng, E171 (v56) dựng trên v54.
- 2026-12-03: F297 OOD mức object sau hậu kỳ của app (`tools/eval_ood_objects.py`): hậu kỳ lọc ~90 % nét thừa mà thước đo nét đếm; E169 ≈ E166 trên bản vẽ lạ (khớp nhận xét user). Sửa lỗi sập cKDTree trên điểm trùng (trang ô tô dày đặc).
- 2026-12-03: F296 E169 (v54): F2 nét 0,957 cao nhất, POLY 0,9097, H189 bác bỏ (nét thừa OOD +17 %); probe cạnh ngắn → OpenStroke56 (H191) train sau E170.
- 2026-12-03: F295 E168 (v53) xong: H188 vùng xám (object thiếu cạnh 0,104, POLY 0,9075 thấp nhất; vạch ô đỗ xe hết @0,95 nhưng nan miệng gió 0875 tăng ở ngưỡng thấp). Giữ E166 dùng thực tế; E168 làm đối chứng E169.
- 2026-12-03: F293 probe chuỗi vẽ (trần +0,009 F2 nét), OpenStroke55 (H190) để train sau E169; phát hiện refiner v51–v54 không truyền gradient loss chính về thân khi train.
- 2026-12-03: F290 E167 vùng xám (thiếu cạnh 0,098; vạch ô đỗ xe @0,95 hết; ngưỡng thấp tăng nét thừa OOD); tắt đo compile cuối run. F291 OpenStroke54 (H189) để train sau E168.
- 2026-12-03: F288 chọn epoch / ngưỡng theo F2 sau hậu kỳ (`tools/select_by_product.py`, trainer lưu mọi epoch; E166 best @0,70 POLY 0,9133). F289 OpenStroke53 (liên kết chạm 2,5 pt + thứ tự vẽ cho khối cứu nét), H188. Chờ E167 / E168.
- 2026-12-03: F285–F287 probe hướng vector (trần thấp), chế độ recompute nhẹ, lưới ngưỡng tới 0,99, OOD theo ngưỡng checkpoint; E166 xong: Val13 / object tốt nhất, PDF ghép nhặt vạch kẻ ô đỗ xe (H185 bác bỏ theo một tiêu chí OOD). E167 đang train.
- 2026-12-03: F284 E166 (v51) OOM: sửa VRAM bằng tính lại khi backward (11,55 → 3,39 GiB / cửa sổ, cùng toán học); probe object thiếu cạnh (cổng v51 chạm 16–19 % cạnh bị sót); OpenStroke52 (kênh khe đầu nét mọi kiểu nét + che nét ngắn), thẻ `docs/OPENSTROKE52.md`, H187. Chờ log GPU E167 / E166r.
- 2026-12-02: F283 Kiểm toán lỗi đứt thành / sót nét cùng `layer_1` chạm đầu mút (`VME p2–p3`, `2.png`/`3.png`/`4.png`, `OOD5`, `Val13`) và triển khai **`OpenStroke51`** (`docs/OPENSTROKE51.md`, `H185`/`H186`, `+48.667` params trên thân `OpenStroke48`, 0 PDF layer, exact Step-0 parity trên `E155`, `heavy_pen=0,0`, `ribbon_aug=0,25`); sửa 2 test lỗi sẵn (`test_perf_parity`, `test_os41`). Chờ log GPU `E166`.
- 2026-12-02: F282 E164c (đối chứng không augmentation): ô đỗ xe 17 pt, Val13 0,952 nhưng mù dải tam giác, miệng gió 3.134 pt → H182 bác bỏ, `heavy_pen` không giúp. App giữ E164 last.
- 2026-12-01: F281 E164: hết lối tắt "`fs` = không phải ống" (stress ribbon 0 → 0,91 × recall), Val13 0,949; miệng gió 0875 còn → E165. App = E164 last.
- 2026-12-01: F280 "Miệng gió" giả trên chữ (04.ĐHTG): mặt nạ chữ tô trắng bị bộ dò miệng gió nhận; nét vô hình không còn tạo object (206 → 1 trên trang user; Oracle GT 1.742 → 1.706, 36 cái bỏ đều là mặt nạ lọt vào nhãn). Chưa commit cùng bộ dò (thay đổi chưa commit của phiên trước).
- 2026-12-01: F279 E163 kém trên bản vẽ lạ: F270 viết lại dải tam giác thành nét dày (ô đỗ xe = ống) và fine-tune nối tiếp học thuộc (miệng gió 0875). `ribbon_canon` theo checkpoint, `ribbon_aug`, `heavy_pen`, công cụ OOD mù + stress, thẻ OpenStroke50 (E164 / E164c), test `tests/test_f279_ribbon.py`. Tiền xử lý từ nay chỉ trích xuất + bước không mất thông tin (user).

- 2026-12-01: F278 hậu kỳ FIRE chấm Live trên mọi trang có điểm của e162 (Val 13 + 67 trang Train chạy CPU TTA×1 + OOD), user: số hậu kỳ phải tính toàn bộ file, không chỉ Val. Thêm luật ô chữ cho hysteresis (`GLYPH_MAX_DIAG = 8`, `SYMBOL_MIN_SEGS = 3`) và `chain_ratio = 0,05`: Train main/branch 0,909/0,910 → 0,935/0,951, fitting đúng loại 0,751 → 0,903; Val 0,926/0,932 → 0,927/0,933; âm tính 31/31 sạch. Công cụ `tools/eval_fire_postproc_all.py`, `tools/fire_error_groups.py`. Chưa commit.

- 2026-12-01: F277 hậu kỳ FIRE (user, `333.pdf` + `fire.pt`): nét fill (PLINE có độ rộng xuất thành tam giác) đổi thành đường tâm trước khi dựng đồ thị (hết cạnh chéo, Tee giả ở góc); đóng vòng main dùng `ring_mode="hybrid"` (branch model chắc chỉ đổi khi chính khối song liên thông của nó là vòng main). 333 Live main 0,967 → 0,988, branch 0,901 → 0,916, fitting đúng loại 0,952 → 0,970; Val Live 13 trang main/branch +0,001, không trang nào tụt quá 0,004; Train/Val Oracle, PLUMBING, 6 PDF OOD không tụt. Chưa commit.

- 2026-11-27: README và thẻ kiến trúc theo khuôn OpenOBB (user): README bỏ tên nội bộ, chỉ giữ cách dùng / train / suy luận / `compile` / các kiến trúc. Viết lại 10 thẻ phát hành (28, 29, 30, 31, 34, 41, 44, 45, 46, 47) theo mục OpenOBB: bằng chứng → bài học / cơ chế / kỳ vọng / chứng minh sai → chi tiết → kỳ vọng ghi trước → lệnh → kết quả thật (+ phụ lục theo lớp ở 28 và 46, tham số đo từ checkpoint: v28 17,13M, v46 17,34M); `RESEARCH_CARD_TEMPLATE.md` theo cùng khuôn. Đối chiếu lại tiêu chí: E151 (H174) chạm một tiêu chí bác bỏ (`0875 *G` raw 2.668 > 2.500 pt) và chưa vượt E145 ở POLY TB (0,8546 so với 0,8557), thẻ cũ ghi "đạt 5/6".

- 2026-11-27: Tốc độ CPU và `compile` (user): máy dev không có MSVC `cl` → `torch.compile` trên CPU không chạy (OpenOBB cũng tự rơi về bản thường khi thiếu trình biên dịch C++; số "+12 %" của OpenOBB đo trên GPU G4). E151 `last_deploy.pt`, CPU eager TTA ×1: `UAT_clean_B2_1-200_v1` 8.965 shape 1,0 s / trang, `HVAC-B2` 338.458 shape 32,8 s (model ≈ 90 %). Script `tools/bench_cpu_compile.py`. Cuối mỗi run train GPU: `openstroke/speed_report.py` đo `best_deploy.pt` compile tắt / `compile=True` trên trang val, in ở dòng cuối log + `result.json["deploy_speed"]`. README mục "Tốc độ và `compile`".

- 2026-11-27: Đưa model HVAC vào hệ thống (user): module `extract_duct` nhánh `feature/hvac-duct-vector` (engine `vector`, chỉ cần JSON drawing, gọi endpoint ai-torch-service, hậu kỳ trong module) và worker `duct-extraction` cùng tên nhánh (không tải PDF, không đọc fact layer). User: module không được import / nhắc tên gói model → hậu kỳ là code sinh bởi `tools/export_duct_post.py` (tree-shake AST, bỏ comment / docstring, kiểm parity tuyệt đối trên trang thật: 172 / 61 object), model chỉ qua HTTP; endpoint mẫu `python -m openstroke.endpoint <.pt>` (0.48.6). Gói: hậu kỳ không cần torch, torch thành extra `[torch]` (0.48.5). E2E 2D.pdf (38.798 shape) qua endpoint local: 1.011 object, trùng đường import trực tiếp. Hai nhánh mới commit ở máy, chưa push; tầng 2 Extract_HVAC vẫn chặn trang không layer.

- 2026-11-27: Chạy được trên nhiều loại GPU (user: RTX 2070 SUPER sm_75 báo không hỗ trợ / không có bf16, lần đầu GPU chậm hơn CPU). `openstroke/gpu.py` tự nhận GPU: bản torch không có kernel cho kiến trúc → CPU kèm cảnh báo; bf16 chỉ khi native (sm_80+, trước đây `is_bf16_supported()` trả True vì giả lập trên Turing); Volta / Turing dùng fp16 (infer gặp inf / NaN thì chạy lại trang bằng fp32, train fp16 tràn liên tục thì chuyển fp32); TF32 chỉ sm_80+; `cudnn.benchmark` tắt khi infer (ảnh nhánh ảnh tới 48 kích thước, dò kernel lại mỗi kích thước mới); channels_last chỉ CPU / half precision; warm-up trang A1 trên CUDA. `amp_dtype=None` trong `predict_page` nay là fp32 (trước ngầm fp16). Ép tay: `OPENSTROKE_AMP=bf16|fp16|fp32`, `OPENSTROKE_CUDNN_BENCHMARK=1`. Test `tests/test_gpu.py`; chưa đo trên GPU thật.

- 2026-11-24: F224 chấm đầy đủ `val_scores.npz` của `E140–E142`: **`E141` dẫn đầu toàn diện** — F2 nét `0,929 / 0,948`, `PureObj(mx)` **`0,817 / 0,805`** (vượt 0,80 cả hai tập), `6clsObj` `0,793 / 0,630` (GT-only, chạm 93,6 % trần Oracle `0,673`) và `0,814 / 0,611` (`models/hvac_faces.joblib`). Định vị đúng dòng code nút thắt hậu kỳ `openstroke/hvac_faces.py:101` (`_caps` bỏ qua `Chân rẽ` thẳng hở đầu → R 0,356). Sửa `run_app.bat` gọn như OpenOBB (trỏ sẵn `E141 best.pt`).
- 2026-11-24: F223 nhận log 3 `E142` (`openstroke31` từ đầu + `paste=0.5 paste_mode=fg`, 20ep, 0,82 h): so với `E140` cùng từ đầu, F2 nét tăng `all 0,900→0,913`, `Viewer8 0,884→0,911` (chữa dứt điểm 2 trang sập `vw_2f3d +0,251` và `vw_579f +0,225`, 13/13 trang `0,870–0,967`), `GT5 0,916` không tụt; `CC` ep15 `@0,60` `0,772/0,708` (ep20 `0,787/0,735`, nhưng `vw_62b1_p2` **0,889** và `vw_62b1_p3` **0,768** phá lỗi gộp cụm). `E141` vẫn đứng đầu toàn diện (`0,940` all / `0,948` Viewer8 / `0,769` Viewer CC).
- 2026-11-24: F222 nhận log 2 `E140` (`openstroke31` từ đầu 20ep, 0,82 h): F2 nét all `0,900` (`GT5 0,919`, `Viewer8 0,884` do tụt đúng 2 trang `vw_2f3d 0,625` / `vw_579f 0,666` trong khi `E141` có tiền huấn luyện đạt `0,956 / 0,945`), Object `CC` `GT5 0,800` (`P 0,750`, `doc000201 0,930`) / `Viewer8 0,721`. Khẳng định tiền huấn luyện CAD là bắt buộc; đồng thời tìm ra nguyên nhân gốc lỗi gộp cụm `CC` của cả `E141` & `E140` (`vw_62b1_p3 pred 116–119` vs `E122 184`): 1.038 cụm `source=agent` `≥ 6` nét trên 168 trang Viewer train chưa chạy `split-giant` (`3,22` nét/obj vs `1,88` ở Viewer gốc).
- 2026-11-24: F221 nhận log 1 `E141` (`e141_e122_ft_e13v2`, 0,68 h, best ep 12): F2 nét không layer **toàn bộ 13 trang 0,940**, **`Viewer8` nhảy `0,910 → 0,948` (+0,038; 8/8 trang `0,936–0,964`)**, `GT5 0,929` (`P 0,823→0,867`). Object `CC` trong log: `Viewer8 0,762→0,769`, `GT5 0,810→0,789` (7/13 trang ≥ 0,803, nhưng `vw_62b1_p3` gộp cụm `pred 184→119`). Chờ `val_scores.npz` chấm `PureObj(mx)` + `6clsObj` và chờ các log kế tiếp (`E140`, `E142`, `E140c`).
- 2026-11-24: F220 hoàn tất Pass 2 (71.853 object sạch, 0 khối gộp, 0 wipeout), kiểm toán 25 trang GT + thêm `doc000183_p0001_gt170` (98,6 %), chấm lại trọn bộ `E114–E126` + Oracle trên `val8` sạch (`openstroke31` E122/E123/E124 đạt `PureObj(mx)` 0,80–0,83 trên GT5 và 0,79–0,814 trên Viewer8 sạch trước khi train lại!), dựng `datasets/e13_v2` (201 trang + `folds_gt20.json`) và `datasets/openstroke_e13_v2_data.zip` (721,9 MB), viết thẻ `docs/OPENSTROKE40.md` (H159–H161).
- 2026-11-24: F219 làm sạch trọn bộ 179 trang Viewer (176 HVAC sạch + 3 loại HYDRAULIC) qua `tools/relabel_fast.py` và swarm song song Gemini 4 Neon (XHigh). Dựng `datasets/e13_v2`, `datasets/openstroke_e13_v2_data.zip`, trình xem nét 176 trang. Chấm lại val8 sạch: E121 0,915, E125 0,911 (sát GT5).

- 2026-11-23: F218 ảnh lỗi E122 (nhãn Viewer thiếu / lệch quy ước làm Viewer8 đo lệch). E139 / H158 tăng cường cắt / gộp nét, dữ liệu e12s; E138 / H157 gom theo layer_1.

- 2026-11-23: User cho đẩy sổ cái lên GitHub (repo public): `research/*.md` không còn bị gitignore; probe / json / txt vẫn ở máy.

- 2026-11-23: User cho phép tiền huấn luyện không nhãn trên kho HVAC (mục 0.14). Dựng `datasets/u1` (272 trang / 36 PDF, 1 trang trùng val bị loại), thẻ OpenStroke39 / H156.

- 2026-11-23: F215. Probe token-mảnh: ×3,85 token, trần object chỉ +0,042 (0,958 → 1,000) → không qua cổng 0.12, không mở OpenStroke39 token-mảnh. E135a học thuộc từ epoch 3 (0,837 → ~0,82). Nút thắt là tổng quát / dữ liệu.

- 2026-11-23: F214 E135b xong (GT5 0,785 TTA, khoảng cách tới ~0,10). User nhắc dùng dữ liệu web gán nhãn: thêm E135c / H155 = image_first + 171 trang Viewer của e12.

- 2026-11-23: OpenStroke38 + H154: nạp backbone detector OpenOBB vào nhánh ảnh (`obb_backbone_state`, model mới nhận `img_backbone` / `img_weights`); E136d detector chỉ ảnh GT-only, E136 con mắt OpenOBB. Preset openstroke36 / 37. Bản 0.36.5 đã lên GitHub + GitLab. Chưa train.

- 2026-11-23: OpenStroke38 / H153: nhóm đặc trưng `image_first`, train3 cho mọi run GT-only, thẻ và lệnh E135a / E135b. Chưa train.

- 2026-11-23: E134 dừng ở epoch 8 theo user; H152 chưa kết luận (ứng viên cố định 0,678 so với E128 0,671, trong nhiễu; native chưa đo), không chạy lại. User cho phép dữ liệu Viewer HVAC sau khi mở lại dự án #19 và rà lại trang (mục 0.13); kế hoạch `docs/VIEWER_HVAC_DATA.md`.

- 2026-11-20: Triển khai E134, gán target cho nhóm có đủ nét đúng để đầu mask học bỏ nét thừa. Công thức train và chẩn đoán đăng ký trong thẻ E134 trước Colab.

- 2026-11-20: Ghi log Colab E133, best epoch 8, 50,0 GB GPU_mem, 0,45 giờ. H151 bị bác bỏ. Chẩn đoán từ cùng log cho thấy doc200 còn 127/132 GT đủ mảnh trước gộp nhóm, 84 với mask lý tưởng sau gộp và 49 với mask thực tế khi bỏ điều kiện lớp. Không chạy model local.

- 2026-11-20: Lưu trữ 25 thư mục và 27 ZIP dataset dẫn xuất cũ (25.146.049.881 byte) bên ngoài repo trong `F:/Source_code/OpenStroke_dataset_archive_2026-11-20`. Danh sách khôi phục trong `archive-manifest.json`. Giữ e12, nguồn nhãn và các mốc đối chứng.

- 2026-10-20: Tạo repo. Kế hoạch từ session AI_Takeoff; probe đo ở `research/probes/purity_probe.py`.
- 2026-10-20: E0 xong. Chốt toạ độ dùng mực vector của payload (không PyMuPDF), dung sai 0,5 pt, điểm ngoài trang tính trượt
  (sổ cái F2, F3: hai lỗi của cách chấm kiểu AI_Takeoff). Thêm E1.1 (local), E1.3 GBDT + model v1 + notebook Colab theo yêu cầu
  user; fold chỉ là đề xuất, 5 trang GT trùng bị bỏ qua cho tới khi user chọn. Test: `OMP_NUM_THREADS=1 py -3.12 -m pytest -q tests`
  (28 test, khoảng 10 s).
- 2026-10-20: User tạo remote GitHub và push commit `init`. Notebook chuyển sang cài code từ GitHub; zip Colab chỉ còn data.
- 2026-10-20: CLI nhận cú pháp kiểu YOLO / OpenOBB (`openstroke train data=... model=openstroke1 epochs=30 layer_pool=false`),
  song song với `--flag`. `model=<thư mục run>` fine-tune mỗi fold từ `fold<k>/best.pt` của chính nó (không rò val);
  `model=<một .pt>` chạy được nhưng log cảnh báo rò val. Run tự đánh số `runs/train`, `train2`...
- 2026-10-20: Log v1 của user (fold 0): F2 0,810 ở epoch 5 rồi giảm → overfit; VRAM 5 / 96 GB. Đo ngữ cảnh (F8) và pooling (F9),
  viết v2 + khung train mới (`openstroke/engine/`, `data.py`, `serialize.py`, `models/`), lệnh `openstroke bench`. Mặc định
  `model=openstroke2`; v1 vẫn chạy qua `model=openstroke1` và nạp được checkpoint cũ. Test: 40 (khoảng 20 s).
- 2026-10-20: Log v1 đủ 5 fold (user; chạy bằng trainer trước `ed0c90c`). Micro F2 0,714, best ở epoch 5–20, fold 4 0,599. Probe style
  (bảng tra, không học): style ống của fold 3 / 4 chưa gặp trong train ở 51 % / 33 % chiều dài true; bảng tra 0,33–0,47. Model chưa
  biết mode FIRE / HVAC (F14). Bước kế: v2 A / B trên Colab sau khi chạy lại ô cài (lấy `main`).
- 2026-10-20: Augment `restyle` (mỗi màu / độ dày của cửa sổ → giá trị ngẫu nhiên, giữ nhóm; `data.restyle`), mặc định 0,5 cho v2,
  0 cho v1; hạt giống C = `restyle=0` (H11, ghi trước). Notebook: thứ tự A → C → B, thêm ô GBDT (CPU) và gom `runs/e1_gbdt` vào zip.
  Test: 42.
- 2026-10-20: Lần chạy v2 đầu trên Colab không học (BCE kẹt ln 2, đoán `true` mọi shape). Hai lỗi: khởi tạo mặc định (logit như nhau
  mọi shape) và Lovász hinge kéo ngược BCE. Sửa: xavier + bias 0, Lovász trên xác suất; kiểm 60 bước CPU trên trang thật. Test: 43.
  **Luật mới:** trước khi gửi kiến trúc mới lên Colab, chạy vài chục bước trên trang thật ở CPU, loss phải rời ln 2.
- 2026-10-20: v2 sau sửa học được (fold 0 ep 9: F2 0,821, F2@0,5 0,800). Thêm `parallel=N`: mỗi fold một tiến trình con trên cùng
  GPU (`--child`, log `fold<k>/train.log`), tiến trình chính in dòng val từng fold và gộp summary; kết quả trùng chạy tuần tự (test).
  Notebook mặc định `parallel=5`. Test: 44.
- 2026-10-20: Thêm PLUMBING (remote `aitakeoff.leductu.online`): 195 trang CTN, payload tạo bằng venv AI_Takeoff, dataset `e1`, fold 5,
  `plumbing_share`, `mode_input`, mốc đoán-tất-cả in trong log. Lượt sync remote đã đổi ID tài liệu và xoá cache cũ: build lại từ
  AI_Takeoff giờ cần `tools/make_payloads.py` trước. Resume khôi phục đủ tham số của run cũ. Test: 48.
- 2026-10-20: App Streamlit thử model (kiểu OpenOBB). Kiểm: đặc trưng từ payload trùng tuyệt đối đặc trưng trang train (2 trang thật);
  `Predictor` với `openstroke_v2.pt` của user (run A fold 0, epoch 50) trên 2 trang val của fold 0 ra micro F2 0,8436 so với 0,8435
  trainer báo. CPU 1 luồng: trang 152k shape ~22 s trích + 6 s đặc trưng + 42 s model. Test: 49.
- 2026-10-20: Phân tích lỗi checkpoint fold 0 (`research/probes/error_probe.py`): FP FIRE là ống của hệ khác (thoát nước, hút khói;
  F17); FN HVAC phần lớn là nét kiến trúc bị quy tắc polygon gán true (F18, chờ user quyết). Probe tên layer (F19): tên có nghĩa xuyên
  bản vẽ ở 2 / 5 fold. Thêm đầu vào `layer_names` (zero-init, `name_drop`), thứ tự E4 thành PM → PMN → P, notebook 3 ô chạy nguyên.
  Test: 53.
- 2026-10-20: User duyệt quy tắc HVAC v2 và giao toàn quyền nghiên cứu (mục tiêu: 1 model + 1 logic hậu kỳ, sát GT nhất). Build
  `e2`: FIRE / PLUMBING trùng e1; HVAC −14,9 % chiều dài true (kiến trúc, xe, nội thất, chữ). Mốc đoán-tất-cả fold 0–4 của e2:
  0,574 / 0,401 / 0,267 / 0,292 / 0,451; fold 5 0,133. Notebook chuyển sang e2. Test: 54.
- 2026-10-20: Thêm `group_context` (H16): nhóm style kiểu `layer_1` (`data.style_ids`) + attention giữa token nhóm layer / style,
  zero-init, trước head. Notebook thêm ô PMNG; thứ tự A2 → PMN → PMNG → PM → P. Test: 56.
- 2026-10-20: Log A2 (epoch 8–9) cho thấy `parallel=5` chậm hơn chạy lần lượt ~20 % trên G4 (sổ cái F21): notebook bỏ `parallel=5`.
- 2026-10-20: User muốn bớt fold và kiến trúc thông minh hơn. Tập dev cố định (`folds_dev.json`). Probe quan hệ (F22): đồ thị nối
  đầu-cuối / khe / chữ T gần như thuần nhãn → **OpenStroke3** (`RelationBlock`, `relations=2`, zero-init). `category` của pdf_etl
  bị loại (phủ ít). Test: 59.
- 2026-10-21: `model=` bắt buộc như YOLO (thiếu thì báo lỗi; `resume=true` đọc lại từ run cũ). Tên kiến trúc: `openstroke1`,
  `openstroke2`, **`openstroke3`** (= openstroke2 + 2 RelationBlock). Hướng dẫn Colab từ nay chỉ đưa nội dung cell 4. Test: 60.
- 2026-10-21: D-PMN (PLUMBING + mode + tên layer cùng lúc) tụt về gần mốc đoán bừa (F23); dừng. Mốc dev mới = openstroke2 sạch
  (`modes=fire,hvac`, `modes=` nhận danh sách), mỗi run thêm một yếu tố: D0 → D3 (openstroke3) → DP (PLUMBING). `layer_names` tạm
  loại. Log in F2 từng trang val mỗi epoch khi val ≤ 12 trang. Test: 61.
- 2026-10-21: D0 (v2 sạch, dev) F2 0,575 ở epoch 6 (F27). Tìm ra nguyên nhân chung của các lần sụp: embedding N(0,1) (F26). Train bị
  nghẽn CPU (F24) → `gpu_batch`. Rà SOTA (LitePT, PTv3, VecFormer, SymPoint-V2, CADSpotting, Sonata) → **OpenStroke4**
  (`model=openstroke4`, nhanh 1,6× trên CPU). Test: 66.
- 2026-10-21: v4 trên G4 **chậm hơn** 1,7× và cũng sập trang lạ như v2. Probe dịch phân phối (F28): lối tắt "thống kê layer của trang".
  Thêm `feature_drop=` (ẩn nhóm đặc trưng, lưu trong checkpoint), `gpu_batch` mặc định tắt, `openstroke bench data=...` đo tốc độ thật
  trên GPU (dựng batch CPU / GPU, bước model). Checkpoint cũ vẫn nạp được. Test: 68.
- 2026-10-21: E8 nhãn giả: payload cho 175 trang có output pipeline mà không có GT (`tools/make_payloads.py --pages-json`), `openstroke
  build-pseudo` (cùng quy tắc nhãn GT, đổi tên PLUMBING `ỐNG` / `ÔNG` → `Ống`), `merge-data`, `tools/make_pseudo_folds.py`. 170 / 175
  trang đạt chốt toạ độ; train FIRE / HVAC 23 trang GT + 30 trang nhãn giả. Test: 70.
- 2026-10-21: D0-nl (D0 + `feature_drop=layer_stats`) dev F2 0,625 (D0 0,580; pipeline 0,947), best vẫn ở epoch 2. `2.FIRE FIGHTING PLANS`
  R 0 suốt run: kiểu vẽ `PTN-*` chỉ có ở `333.pdf` (đang bị bỏ vì hai bản GT; F31). Mốc của E8 đổi sang D0-nl trước khi E8a chạy.
- 2026-10-21: Agent tự chạy Colab qua CLI (user cấp 50 CU, dùng 25,8). E8a (nhãn giả) 0,653, E8b 0,622, E10 0,644, E11 0,662, E12 bác bỏ;
  hậu kỳ `graph` ổn định nhất; tốt nhất E11 + `graph` 0,695 so với pipeline 0,947 (F32).
- 2026-10-22: Lô agent thứ hai (user cấp ~73 CU, dùng 52,6). Nhiễu giữa seed 0,0125 (3 seed). Tiền huấn luyện che nét trên 429 trang chưa
  nhãn là cải thiện duy nhất vượt nhiễu (+0,024); tốt nhất model + hậu kỳ `style` 0,720 so với pipeline 0,947 (F33). Ghi cache đặc trưng
  thành nguyên tử; `tools/colab_keepalive.py` (VM bị thu hồi 2 lần khi không ping). Test: 71.
- 2026-10-22: Model hai đầu (E24) + đối chứng (E25), 5 fold. Chọn layer bằng vector ngang bộ chọn ảnh, bù đúng các trang bộ ảnh sập; hợp
  hai bên không trang nào sập (F35). Sửa `resume=<run>` (lấy sai data), keepalive không còn tin vào danh sách session (mất đăng nhập giữa
  chừng làm mất fold). CU: 471,02 → 419,44 (~9 CU của VM OpenOBB khác). Test: 72.
- 2026-10-22: E26 (tiền huấn luyện chỉ trên trang không có GT, rồi model hai đầu) +0,04 F2 nét và +0,13 độ thuần chọn layer trên 3 / 5 fold;
  E27 (tên layer cho đầu layer) bác bỏ. User hạ sàn CU xuống 350; dừng ở 375 vì user đang chạy 2 VM khác. Test: 73.
- 2026-10-22: E26 chạy bù đủ 5 fold (fold 4–5 trên VM mới bằng `resume=`): F2 nét 0,781, chọn layer 0,813 / 1 trang sập. Số dư 354,96.
- 2026-10-26: E28 (ảnh + vector trong một model) 5 fold: F2 nét 0,809, +0,028 so với chỉ vector, FIRE +0,05; chọn layer 0,858. ~20 CU
  (324,75 → 304,73). Test: 75.
- 2026-10-27: E30 (độ đậm) 0,818; E31, E33, E34 loại (sàng lọc 2 fold, ~19 CU). Phân tích lỗi 0 CU (F40) + E35 hậu kỳ học 0,817: lỗi hệ thống,
  đòn bẩy còn lại là nhãn giả FIRE từ pipeline. Số dư 250,49 CU (sàn 200).
- 2026-10-27: E29 hậu kỳ đồ thị (ngưỡng kép + bỏ cụm ngắn) bác bỏ: precision +0,08 nhưng recall −0,05. Nét xám ít là ống hơn nét đen 4 lần (F39)
  → E30 (`restyle_mode=order` + `img_lum=true`) 5 fold F2 0,818 (E28 0,809): HVAC 0,860 (+0,023), FIRE 0,708 (−0,027). E31 (`pool_by=style`)
  bác bỏ (−0,039 trên 3 fold). CU 304,73 → 269,71. Test: 78.
- 2026-10-27: Sàng lọc rẻ 2 fold (user: thử ít CU, loại sớm): E33 (`img_lum` riêng) 0,698 và E34 (ảnh 1,5 px / pt) 0,734 so với E28 0,737
  trên fold 4–5: cả hai loại. Cấu hình tốt nhất vẫn E28 / E30 (0,809 / 0,818, chênh trong nhiễu seed). CU 269,71 → 250,49. Test: 79.
- 2026-10-27: F41: nhãn là quan hệ hình học với đường ống → hậu kỳ nét-dọc-nét, E30 5 fold 0,837. E36 (bỏ loss nét trùng) bác bỏ;
  E32 (tiền huấn luyện có ảnh) qua sàng lọc 2 fold, chờ CU cho 3 fold còn lại. F42: FP nằm trong cụm lớn. CU ~250 → ~208,5. Test: 80.
- 2026-10-28: User: nhãn pipeline không đáng tin (chỉ GT sửa tay), không thêm data, tập trung kiến trúc mới, sàn CU 150. OpenStroke5
  (`docs/OPENSTROKE5.md`): FPN tới stride 4 + layer4 cho nhánh ảnh (E37), thêm loss pixel dày đặc (E38). Test: 81.
- 2026-10-28: E37 (FPN stride 4) 5 fold 0,847 sau hậu kỳ, vượt E30 0,837 (FIRE +0,022); E38 (loss pixel) bác bỏ. CU 206,5 → 159,8 (~11 CU là
  VM người dùng chung tài khoản). Test: 81.
- 2026-11-02: `README.md`, `LICENSE` (proprietary như OpenOBB), `THIRD_PARTY_NOTICES.md`, `LICENSES/`; metadata license và đủ dependency (thêm torch, torchvision, scipy, matplotlib) trong `pyproject.toml`. Thẻ v2, v3, v5 có kết quả thật; thêm thẻ tổng hợp `docs/OPENSTROKE2_IMAGE.md`. Pipeline trên đúng 31 trang val: ~0,957. Test: 82.
- 2026-11-02: User: pipeline phải là một thể, model giữ recall, hậu kỳ lọc noise. Trần lọc theo điểm số thấp (F46). E37 chọn layer + logic HVAC 0,925 so với pipeline 0,939 trên 8 trang đo được (F47); chưa có FIRE. 0 CU.
- 2026-11-02: App thử model: thả PDF rồi chọn trang trong danh sách có ảnh thu nhỏ, mặc định E37 fold 0. Chưa có hậu kỳ trong app. Sàn CU 10; E47 và E48 chạy song song.
- 2026-11-02: App chạy nền, hiện tiến độ và thời gian từng bước, có hậu kỳ: FIRE / PLUMBING nét-dọc-nét, HVAC chọn layer + logic hình học (chỉ chữ PDF). `openstroke/postprocess.py`, `tools/run_hvac_logic.py`.
- 2026-11-02: E50 bác bỏ theo nhãn hiện tại; nguyên nhân là nhãn (F51). App: nạp model một lần, tiến trình riêng, chỉ giữ layer model chọn sau hậu kỳ. Đề xuất nhãn v3, cần user duyệt và thêm CU để train lại.
- 2026-11-02: Hậu kỳ mới và song song cửa sổ (F52–F55). App sửa lỗi tiến trình model chết khi viewer đang đọc file trạng thái; 2 tiến trình cửa sổ khi còn ≥ 12 GB trống. E48 bác bỏ, dừng VM theo lựa chọn của user. Test: 94.
- 2026-11-03: User: chỉ nét của GT là `true`, kết quả phải giống GT. Nhãn v3 (`datasets/e5`), hậu kỳ app theo v3, `calibrate` tránh chọn tham số làm sập trang, bỏ lọc layer sau logic ở HVAC. Chưa train lại, 0 CU. Test: 99.
- 2026-11-03: E54 (E37 train lại trên nhãn v3, 2 fold): model một mình 0,564 → 0,740, kết quả cuối 0,818 → 0,820, trong nhiễu. CU 13,78 → 3,83, VM đã dừng.
- 2026-11-03: User xem hai bản GT `333.pdf` và chọn bản B (F59). Phát hiện nhãn FIRE v3 còn gọi ký hiệu nhỏ là ống, chưa sửa. 0 CU. Test: 99.
- 2026-11-03: E55, 0 CU. Nhãn `e6` sát GT hơn; hậu kỳ FIRE theo tên layer và màu; đo chốt pipeline + model và trường hợp không layer; thẻ OpenStroke6 (chưa có code). Test: 102.
- 2026-11-03: `run_app.bat` và app mặc định E54 fold 3 (hậu kỳ `runs_colab/e54/postprocess.json`), thay E37 fold 0. Chốt pipeline + model (H73) không có trong app vì cần chạy AI_Takeoff.
- 2026-11-03: `MB TH4.pdf`: bước đặc trưng không bỏ nét nào; nét đứt theo GT mất khi chạy luồng FIRE, luồng HVAC giữ đủ (F64). Ghi H75 thử bỏ đặc trưng phụ thuộc trang sau E56.
- 2026-11-03: Viết đủ thẻ OpenStroke6: thứ tự E56–E61, tiêu chí H74–H76, lệnh E56; ghi rõ E13, E31, E12, E48 đã thất bại và điểm khác. Chưa có code tầng nhóm. 0 CU.
- 2026-11-03: Đo chi phí train và suy luận từ log có sẵn (F65): ~25 phút, ~4,2 CU một fold; `patience` không giúp; thêm luật dừng run thua ở epoch 6 vào thẻ OpenStroke6. Chưa đổi code. 0 CU.
- 2026-11-06: E62 HVAC ra thẳng object: nhãn object từng nét (`e7`), đầu `obj_head`, đo trần và pipeline ở mức object (0 CU). Test: 108.
- 2026-11-06: Hai version cho HVAC không layer; version B chép gói OpenOBB vào `openstroke/obb` (repo OpenOBB không sửa, nhánh thử bên đó đã gỡ). E62nl, E63, E64 đang train. Chưa push `openstroke/obb`. Test: 120.
- 2026-11-07: HVAC không layer: sửa lỗi vẽ trang đen, E68a 0,564, E69 (vector + members, từ E68a) 0,579; xoay / lật, chữ PDF, 2 px / pt bác bỏ. ~87 CU, số dư 454. Chưa push `openstroke/obb`.
- 2026-11-10: User giao quyền chủ động nghiên cứu và duyệt đưa mã training OpenStroke11 lên main cho Colab.

- 2026-11-11: Log E86, 2026-11-11 có val 1–3, R cổng tốt nhất 0,892, R sau giải mã ep3 0,629. Chờ F2 object. Console mới ưu tiên bảng F2/Recall/Precision cuối run; chi tiết trong file.

- 2026-11-11: F87, graph với score_pack được chọn best.pt theo F2 object toàn trang ở từng epoch. Patience, CSV và best epoch cùng metric. Resume chấm lại best mAP cũ. Kiểm thử trainer xác nhận epoch có F2 cao nhất thắng dù mAP hộp tăng.

- 2026-11-11: F87 qua 140 test, 1 skip; worktree phát hành qua 15 test liên quan. Test chọn best dùng trainer thật: F2 giảm thì giữ best cũ dù mAP tăng; resume mAP-best được chấm lại. Cache GT khớp bộ chấm gốc.

- 2026-11-11: F88, train graph F2 dùng lại điểm best epoch ở bước cuối; bỏ suy luận/chấm lặp. score_final=True để yêu cầu thêm phép so sánh. Log E86 gửi thêm vẫn dùng đường chọn mAP và dò hộp cũ.

- 2026-11-11: F89: E86 đầy đủ, best epoch9 mAP; gate R chiều dài 0,869 và decode R 0,689, bác bỏ H101 ở điều kiện cổng. F2 hộp 0,494; F2 object chưa đo do thiếu pack.
- 2026-11-11: F90: code v12 thống nhất xác suất/loss và app không layer; suite 148 pass/1 skip trước hai test bổ sung, 18 test graph/v12/trainer-resume sau bổ sung pass. Kiểm syntax Python/JS/notebook; không train CPU/GPU để điền accuracy. Phát hành theo quyền push main user đã cấp.

- 2026-11-11: F90 phát hành: worktree main qua 39 test OBB / 1 skip; pip install gói phát hành sang thư mục sạch nhận graph_unified/graph_f2 và module calibration. Chưa chạy GPU.

- 2026-11-11: F91, tách đánh giá OpenStroke vector khỏi mAP hộp và bỏ lượt chấm/log dư. 44 test OBB pass/1 skip; trainer thật và resume có guard cấm gọi box validator trên luồng mặc định. Không đổi loss/architecture, không đo accuracy/thời gian GPU.

- 2026-11-11: F91 hoàn tất kiểm bản phát hành: 21 test chọn best/val/vector-score/v12 pass; toàn nhóm OBB trước đó 44 pass/1 skip. Phát hành protocol vector riêng lên main theo quyền user đã cấp.

- 2026-11-11: F92: E91 chưa vào epoch, lỗi file pack do path thiếu OpenStroke9/. Thêm kiểm sớm cho pack nếu chủ động dùng legacy.
- 2026-11-11: F93: user chỉ ra dataset đã đủ và giao dọn workflow. Native GT dùng inst/pid/lớp sẵn có, không yêu cầu ZIP; 8 trang đã kiểm IDs. Độ dài token khác độ dài đầy đủ, protocol tách riêng; giữ matched controls và tiêu chí trước khi có kết quả native. Có gt_coverage để không nhầm GT có nét với toàn bộ raw labels.
- 2026-11-11: F93 kiểm: 162 test toàn bộ pass/1 skip, sau UI nhóm liên quan 21 pass; Chrome headless qua ẩn/khôi phục options; geometry app mới khớp helper cũ; native GT đọc đủ 8 trang. Chưa train GPU, không infer accuracy CPU.

- 2026-11-11: F93 phát hành: worktree sạch qua 28 test liên quan/1 skip (dataset local không đi cùng source); pip install riêng nhận validator native và lệnh v12 không score_pack. Main phát hành theo quyền user đã cấp. Không đưa dữ liệu/weights vào Git.

- 2026-11-11: F94, bản phát hành training-only qua60test/2skip,9test mới đối chiếu loss/gradient/gradNone/caching. Không đổi recipe/metric/NN. Nguyên mẫu val/CPU ở workspace để làm sau theo ưu tiên user, chưa push.

- 2026-11-11: F94 training-only release qua60test/2skip; cài thử package sạch nhận timing_steps/legacy_vector_padding và không có prototype forward_graph. Phát hành main để Colab dùng cùng recipe v12. Hiệu quả GPU cần log thực.

- 2026-11-11: F94 rebase trên main39db415 để giữ OpenStroke13/seeded; giải xung đột chỉ ghép graph_decode với runtime/timing. Đang kiểm regression mới, không thay decoder.

- 2026-11-11: F94 sau rebase giữ main OpenStroke13/seeded: toàn nhóm OBB 65 pass/2 skip. Bản tối ưu chỉ training, không đổi decoder; chuẩn bị phát hành.

- 2026-11-11: F94 ghép main11aef87 (E93), giữ graph_edge_pos_weight/graph_pool/seeded. Suite OBB 68 pass/2 skip; sau sửa fallback metric legacy, 11 test runtime pass. Chỉ tối ưu training, chưa có benchmark GPU.

- 2026-11-11: User cho quyền chia lại train/val/test và augmentation nhưng chỉ trên GT hiện có; mốc F2 object>=0,80 trước thêm data. Đã ghi mục0, cập nhật luật chia fold cũ. Audit manifest HVAC7: train18GT +25pseudo, val8GT; không đồng nhất 43trangtrain với43GT. Không train/infer mới để điền số.

- 2026-11-11: F98, thay thẻv15Viewer bằng thiết kếinstancequery trênGT hiệncó, đọc lạiF81/F85 đểkhôngnhầm tokenloss vớiGTloss; đăngkýH112–H114. Chưa có accuracy mới, khôngđưa cờCLI chưa tồn tại cho user chạy.

- 2026-11-11: User chốt vòng lặp thẻ nghiên cứu→code/test/main→usertrain/log→đánh giá điểm yếu→kiến trúc mới. Ghi thành mục0.8–0.9, thêm template thẻ, giữ mốc F2object0,80 và quyền tự nghiên cứu.

- 2026-11-11: F99 codev15 hoànchỉnhtrain/val/infer/strip/nativeinstances,lọcGTtừZIPcũ,pilot10/20lịch50.197test/2skip trước yêu cầu dừngtestCPU;usertrainColab/gửilog. KhôngchạytestCPU/modelthêm,sẽpháthànhmain.

- 2026-11-13: OpenStroke27 (data Viewer, split cân đối hvac10b): E111 sau 5 epoch 0,643 so với mốc 0,629, box detector dừng ở đây. Đo lại hướng nét + logic (F139–F142): E37 + logic 0,865 ≈ pipeline. OpenStroke28: model nét không layer + logic; code, test, dataset e8, thẻ xong, chờ user train.


## Khôi phục từ bản workspace cũ (2026-11-13, đồng bộ nhánh main)

Các dòng dưới đây chỉ có trong bản làm việc cũ trên máy, chưa từng lên GitHub; giữ nguyên văn để không mất ghi chép.

> **User 2026-11-11 / F93:** workflow v12 dùng GT inst/pid + labels có sẵn trong dataset upload; score_pack là lựa chọn legacy, không bắt buộc. Chấm F2 vector trực tiếp; protocol dataset_vectors.sampled8.v1, không so lẫn baseline pack/exact. Giữ 7 trang so sánh, không đổi fold/loss.
- [ ] **MCP Viewer (2026-11-10):** đã thêm `viewer-lam-viec` vào cấu hình Codex, xác thực trực tiếp và đọc dự án HVAC #19. Bộ `Labels V1` có 162.900 nhãn, 0 trang `completed` theo Viewer. Đang kiểm tra bản xuất mẫu nhãn, chưa nhập vào dataset.
- [ ] **E83 / OpenStroke9 (2026-11-10, H97, F80):** đầu membership đọc ảnh stride 4 tại hai đầu nét và hình học theo hộp, bật bằng `endpoint_members=true` từ E69. Code và kiểm thử khởi tạo xong. Chờ chạy cặp đối chứng trên `obb_hvac7` (thẻ `docs/OPENSTROKE9.md`), chưa có số val. ZIP `datasets/openstroke_hvac7_data.zip` chỉ chứa dữ liệu. Notebook `colab/OpenStroke9_E83.ipynb` cài từ GitHub `main` (e0ce17c) và đọc E69 riêng trên Drive.
- [x] **ELC Line / OpenOBB (2026-11-10):** Viewer PDF_ELC #39, bộ nhãn `line`. ZIP `datasets/viewer/elc_line_yolo_obb_full.zip` và notebook `datasets/viewer/OpenOBB_ELC_Line_Full_Colab.ipynb`. Ảnh PNG nguyên trang 2.560 px cạnh dài, chỉ `submitted`/`completed`, DEV train 118 trang / 59.527 OBB, QC val 42 trang / 3.517 OBB. OpenOBB prepare đọc đủ nhãn và giữ nguyên trang, chưa train. Đã vẽ và kiểm tra 5 ảnh trong `datasets/viewer/elc_line_box_preview/`. Notebook theo mẫu `OpenOBB_2.ipynb`, chỉ đổi đường dẫn ZIP ở cell 3.
- [x] **ELC Line chỉ đoạn thẳng (2026-11-10):** `datasets/viewer/elc_line_only_yolo_obb_full.zip`. Giữ đúng nhãn Viewer `line` hai điểm, một cạnh. DEV train 102 trang / 1.956 OBB, QC val 31 trang / 580 OBB. OpenOBB prepare đọc đủ, ảnh nguyên trang. Notebook `OpenOBB_ELC_Line_Only_Colab.ipynb` theo mẫu OpenOBB_2, chỉ đổi đường dẫn cell 3. 5 ảnh kiểm trong `datasets/viewer/elc_line_only_box_preview/`.
- [x] **Viewer trang lớn (2026-11-10):** commit local 443926c chia đường vẽ theo lô tối đa 100.000 đoạn. Kiểm Chromium với kết quả đã lưu của H1_KS.pdf (1.192.037 đoạn): ảnh canvas hiện nét nền và nét màu, bật/tắt nét nền và zoom hoạt động. Không chạy lại model; chưa kiểm lại trong cửa sổ app của user.
- [x] **Viewer ảnh nền + markup (2026-11-10):** theo cách AI_Takeoff, dùng ảnh PDF xám (cạnh dài 2.560 px) tới 300% và khi đang kéo/zoom; trên 300% đợi 200 ms rồi vẽ nền vector trong vùng nhìn. Markup là lớp riêng; ảnh nằm trong kết quả tạm của lần thả PDF.
- [ ] **E85 / OpenStroke10 (2026-11-10, H100, F83):** log `e85_graph2` tới hết lượt train epoch 9, có val epoch 1–8. Hộp tốt nhất mAP50 0,423 / mAP50-95 0,397, Members F1 cao nhất 0,699. Đầu đồ thị: F1 cạnh cao nhất 0,063 ở ngưỡng 0,5. Chờ F2 object toàn trang và đối chứng cùng cấu hình.
- [ ] **OpenStroke11 / E86–E89 (2026-11-10, H101–H104, F84–F85):** cổng HVAC trước k-NN, loss cạnh âm khó, đầu lớp cấp object và tile 1× + 0,5×. Training đã lên GitHub main ở 4594b84. Thẻ và lệnh đối chứng trong `docs/OPENSTROKE11.md`. Đã nhận E86 epoch 1–3 (F86): R cổng tốt nhất 0,892, R sau giải mã ep3 0,629. Chờ F2 object và đối chứng.
- [ ] **OpenStroke12 E90/E91 (2026-11-11, H105–H106, F90):** user yêu cầu loss hướng F2 và toàn bộ luồng vector không layer. `graph_unified` thay hai cổng bằng một xác suất HVAC train/infer; `graph_f2` thêm soft-F2 chiều dài. Bắt đầu từ E85, ablation control → unified BCE → +F2, không đổi data/fold/scale. Best bằng F2 graph toàn trang; checkpoint/strip/app/API giữ ngưỡng cùng epoch; launcher vector-only. Thẻ `docs/OPENSTROKE12.md`, notebook `colab/OpenStroke12_E91.ipynb`. Chưa train GPU.
- [x] **Protocol vector riêng (2026-11-11, F91):** auto trên v25 dùng F2 object theo tập nét (graph/members), không chấm hộp mỗi epoch/cuối run; CLI/API val cùng metric; CSV/console vector. `box_diagnostics=True` chỉ khi nghiên cứu. Chi tiết `docs/VECTOR_EVALUATION.md`. Chưa đo thời gian GPU.
- [x] **Score pack preflight (2026-11-11, F92):** E91 dừng trước epoch vì đường dẫn thiếu OpenStroke9/. CLI kiểm tồn tại/manifest ZIP trước dataset/model; resume kiểm cả pack lưu trong run. Không phải lỗi loss v12.
- [x] **Dọn workflow v12 (2026-11-11, F93):** dataset upload đã đủ GT; native validator dùng inst/pid/classes, không cần score ZIP. Console/CSV vector, PNG cuối run, app bỏ NPZ/labels legacy và fallback v9. Protocol có metadata, chấm lại best khi đổi nguồn GT. Notebook bỏ pack. Chưa train GPU/native accuracy.
- [ ] **Ưu tiên user 2026-11-11:** đạt F2 object >=0,80 trên dữ liệu hiện tại trước khi thêm Viewer; mở rộng Viewer đã dừng, giữ payload, chưa train.
- 2026-11-10: MCP Viewer xác thực và liệt kê dự án qua Streamable HTTP. HVAC #19: 299 PDF, 1.122 bản ghi trang mỗi bộ nhãn; `Phân loại layer` có 1.046 trang `completed`. Tạo bản xuất `viewer_json` chỉ nhãn cho asset #2242 để kiểm tra.
- 2026-11-10: OpenStroke9 / E83. Thêm đầu đọc hai đầu nét, tích hợp train, predict và strip. Checkpoint E69 trên một tile thật 371 nét cho box và logit giống tuyệt đối ở khởi tạo. Ghi trước tiêu chí H97. Test: 123 pass, 1 skip. 0 CU.
- 2026-11-10: Xuất ELC qua MCP Viewer, 15 PDF sẵn sàng, 643 trang. Dùng 160 trang đã nộp hoặc hoàn thành; giữ nguyên nhóm DEV/QC. Tách OBB theo đoạn Line, gộp gần thẳng hàng với dung sai 0,45 pt, bề rộng 3 pt, đa giác đổi sang OBB diện tích nhỏ nhất. Tên `thang_mang_cap` dùng trong YAML để trình đọc OpenOBB giữ lớp. Không có `line5` ở train, có 7 box ở val.
- 2026-11-10: Kiểm tra ảnh chồng box từ ZIP ELC cuối trên 3 trang DEV và 2 trang QC. QC_1_50.pdf trang 9 có 28 nhãn Viewer dạng segment. Phép bọc đa giác bằng OBB cho một số box rộng, ví dụ line2 từ đa giác 86 đỉnh thành OBB 1.744 × 590 pt.
- 2026-11-10: User chốt mẫu Colab OpenOBB_2.ipynb. Bản sao ELC giữ nguyên mẫu, chỉ đổi đường dẫn ZIP ở cell 3 sang MyDrive/Dataset/Line/elc_line_yolo_obb_full.zip.
- 2026-11-10: User tách Line khỏi Polyline. Bỏ 7.430 nhãn line nhiều điểm, 1.332 segment và 202 OBB của Viewer khỏi bộ ELC Line. Bỏ 27 trang không có đoạn thẳng hợp lệ, giữ nhóm DEV/QC. Lớp line3 chỉ có 1 nhãn ở val và thang_mang_cap có 6 nhãn ở train.
- 2026-11-10: Đóng gói OpenStroke9 E83 cho Colab theo mẫu OpenOBB_2. ZIP có 43 trang train, 8 trang val, checkpoint E69 và mã. Kiểm CRC dữ liệu, hash checkpoint, cài thử mã và kiểm CLI cả hai chế độ; chưa train.
- 2026-11-10: Rút notebook OpenStroke9 E83 về mount Drive, unzip, pip install và lệnh train CLI theo mẫu OpenOBB_2.
- 2026-11-10: Tách ZIP HVAC7 chỉ ảnh, nhãn, vector và YAML. CRC trùng dữ liệu cũ. Notebook cài từ GitHub, checkpoint E69 tách riêng. Nhánh Git cục bộ d000dc7 đã kiểm lệnh CLI, chờ duyệt push.
- 2026-11-10: User duyệt đưa OpenStroke9 lên main. GitHub main ở e0ce17c, notebook cài qua @main.
- 2026-11-10: Tiếp việc Claude ở 443926c. Chromium headless vẽ được kết quả H1_KS.pdf với 64.314 pixel màu trên ảnh chụp 1.440 × 900; bản cũ cũng vẽ được trong môi trường headless nên chưa tái hiện lỗi ở đó. Kiểm tra thả lại cùng file tạo lượt mới, xoá dữ liệu lượt cũ; yêu cầu lặp trong cùng lượt không chạy lại. JS/Python qua kiểm cú pháp. Không push, không train.
- 2026-11-10: Kiểm viewer ảnh/vector bằng Chromium trên H1_KS.pdf (1.192.037 đoạn), dùng ảnh PDF thật và dự đoán đã có. Qua các bước ảnh → vector → kéo về ảnh → vector, vừa khung, ẩn nền, bấm markup và dự phòng khi ảnh lỗi. Ảnh 2.560 × 1.809; kiểm hướng bằng mẫu nét: 77,4% gần mực ảnh, so với 41,1% và 37,5% nếu xoay sai 90°. Không sửa AI_Takeoff/OpenOBB, không chạy model.
- 2026-11-10: Đọc log E85 `e85_graph2` (F83). Số trên tile cho thấy đầu cạnh có nhiều dương tính giả, đầu hộp gần v9. Log chưa tới phần F2 object cuối run. Chưa chốt H100.
- 2026-11-10: Nhận hai log v9/v10 bổ sung, ghi F85. Triển khai OpenStroke11 theo 4 ablation, thêm probe độ phủ tile và chấm F2/P/R theo trang. Kiểm khởi tạo v10/v11, strip và smoke test cổng trên tile thật (loss 0,8664 → 0,2600). Suite 136 pass, 1 skip; kiểm lại graph/scorer 10 pass sau chỉnh resume/val, kiểm warmup 95 batch và báo F2=0 khi đồ thị rỗng. Chưa train Colab.
- 2026-11-10: GitHub main ở 4594b84. Worktree phát hành qua 10 test; gói pip cài thử nhận đủ ba cờ đồ thị v11.
- 2026-11-11: Nhận log E86 ba epoch đầu, ghi F86. Theo phản hồi user, rút gọn console để ưu tiên F2/Recall/Precision object cuối run. Chi tiết cạnh và lớp nằm trong file log.
- 2026-11-11: F87, checkpoint đồ thị có score_pack được chọn bằng F2 object từng epoch; log gọn F2/R/P/best epoch. Có kiểm thử trainer thật và resume mAP-best cũ. Nhãn GT được cache, checkpoint chấm tạm trên VM.
- 2026-11-11: F88, bỏ chấm lặp sau train graph chọn best bằng F2. Dùng lại điểm best epoch; score_final=True chỉ khi cần so sánh thêm. Log E86 mới gửi đang chạy đường dò hộp cũ, chưa có F2 object.
- 2026-11-11: Log E86 đầy đủ (F89), best epoch 9 có gate R 0,869 < 0,90, bác bỏ H101 theo tiêu chí cổng. F2 hộp 0,494, chưa có F2 object do thiếu score pack trên Drive. Cần chấm graph từ weights đã lưu và cô lập mất nét trước run mới.
- 2026-11-11: F90, chuẩn bị v12 theo H105/H106; kiểm thử ban đầu 5 test v12 và 17 regression đã qua. Đang kiểm toàn suite và đóng gói main; chưa train/claim accuracy.
- 2026-11-11: F90 qua 148 test toàn suite (1 skip); thêm hai kiểm tra trainer v12/app, nhóm liên quan 18 pass. Notebook v12 và app/JS qua cú pháp. Bản v12 chờ train Colab, mốc E85 cùng điều kiện; chưa có accuracy mới.
- 2026-11-11: F91 theo user, tách evaluation vector khỏi mAP OpenOBB, bỏ validation dư và tóm tắt lặp. 44 test ban đầu pass/1 skip; đang kiểm schema CSV và đóng gói.
- 2026-11-11: F92, sửa báo thiếu score pack từ đầu CLI, ghi rõ khác biệt đường dẫn E86/E91. Thêm test cấm setup GPU/dataset nếu pack thiếu và kiểm ZIP không giải nén.
- 2026-11-11: F93 audit dữ liệu sau user chỉ ra đủ GT. Bỏ score pack bắt buộc; native protocol tách rõ độ dài lấy mẫu với số legacy. Kiểm lần đầu 49 pass/1 skip, 1 khác dtype chiều dài app đã sửa giữ float32 như helper cũ; đang kiểm lại.
- 2026-11-11: F93 kiểm cuối: 162 test toàn bộ pass/1 skip trước chỉnh UI cuối; nhóm app/GT/resume/v12 sau UI 21 pass. Chrome headless xác nhận ẩn FIRE/PLUMBING/TTA cho vector, khôi phục đúng cho legacy; backend cố định HVAC/TTA1, chờ modelinfo trước enqueue. Native GT thực 8 trang đọc thành công, không mở score ZIP, không infer model CPU.
- 2026-11-11: F94 training-only phát hành main c59088c, giữ cập nhật E93 cùng nghiên cứu OpenStroke14. OBB 68 pass/2 skip; 11 runtime test pass sau sửa fallback legacy. Workspace dùng code release; nguyên mẫu val/infer đã cất ngoài repo tại C:/Users/HP/.codex/artifacts/openstroke-f94-before-training-release.zip. Không đổi kiến trúc/loss/recipe; chưa đo GPU.
- 2026-11-11: F94 kiểm workspace sau đồng bộ code c59088c: toàn bộ tests/obb 71 pass/1 skip (46,54s, CPU1luồng); diff --check đạt. Main đã xác nhận c59088ce693c793c139ea73ced4656a5bf9d6741. Chưa chạy train hay đo tốc độ GPU.
- 2026-11-11: User làm rõ yêu cầu: đạt F2 validation xấp xỉ0,80 trên obb_hvac7 hiện tại trước khi thêm data. Đã dừng riêng job extraction Viewer của phiên này, giữ 309/520 payload. Chưa build/pack/train Viewer. Converter mới có tests kỹ thuật nhưng nhãn in_progress và alias reducer chưa đủ để khẳng định tương đương GT AI_Takeoff. docs/CURRENT_DATA_GATE.md ghi mốc/metric và các điểm cần cô lập; không khẳng định kiến trúc hiện tại đã đạt hoặc chắc chắn đạt0,80.
- 2026-11-11: Đồng bộ quy tắc user mới nhất: GT hiện có, F2object>=0,80, toàn quyền chia tập/augment/nghiên cứu; bắt buộc thẻ version và vòng lặp code/test→usertrain/log→đánh giá→kiến trúc mới.
- 2026-11-11: Đã phát hành main fb01d64: quy tắcGT-only/F2object0,80/toànquyềnnghiêncứu, template12mục và thẻv15instancequeries/H112–H114. Đã kiểm nội dung, đồng bộ workspace và diff--check; chỉtài liệu, chưa decoderCLI/chưaGPUaccuracy.
- 2026-11-11: V15 code đã push main c4bfe8c; workspace đã đồngbộ source/API/app. NotebookOpenStroke15_E99 vàCOLAB_V15 cópilot10/20giữlịch50,resumeoptimizer,lọcGTtừZIPcũ. KhôngchạythêmtestCPU sauyêucầuuser;GPUaccuracychờlogColab.

- 2026-11-16: F148–F150. Hậu kỳ vùng khép kín, lệnh `openstroke scores` (điểm raw mọi trang, user đề xuất), gói chấm 203 trang, đo nét điểm thấp. Test os28 pass. Chưa có all_scores của E114 (cần GPU).
- 2026-11-16: F151. Hậu kỳ ghép logic + vùng khép kín, tham số chọn trên train; app dùng mặc định. Sửa đường chéo khung chữ và thứ tự góc `qu`. 247 test pass.
- 2026-11-16: F160–F161. Trần lớp từng nét (GT5 0,853, Viewer 0,778); OpenStroke29 code, dataset e9, thẻ; 257 test pass. Chưa train.
- 2026-11-16: F162. E116 (đầu lớp) chấm ở máy: H130 bác bỏ; sửa chọn best khi có đầu lớp, last.pt nạp EMA, `scores split=val`.
- 2026-11-18: F174. E121 (nhãn e11 Elbow vuông vách + chéo, công thức E120): F2 nét 0,853 (E120 0,857); F2 object mặc định GT5 0,820 / Viewer 0,556 (E120 0,827 / 0,544); item đổi nhãn đều ở train nên tiêu chí item của H135 không đo được trên val; H135 không bị bác bỏ, app giữ E120, e11 làm nhãn gốc. Log train in tên bản của run (openstroke30) thay cho bản nguồn / thân mạng.
- 2026-11-18: F175. Probe gom object theo đồ thị cạnh (0 GPU): cạnh oracle 0,984 / 0,985, lớp đúng + gom chạm 0,909 / 0,870, đầu cạnh E120 không hơn gom chạm; nút thắt là đầu cạnh và chọn nét. `research/probes/edge_group_probe.py`.
- 2026-11-18: OpenStroke31 (H136): cờ `edge_pairs`, preset `openstroke31`, thẻ, `tests/test_os31.py`; checkpoint fine-tune từ version cũ lưu tên version mới. Chưa train.
- 2026-11-18: F176–F177. E122 (15 epoch): F2 nét 0,850 (R 0,891); probe gom theo cạnh: H136 đạt, đầu cạnh tách object cả khi không có lớp; nút thắt chuyển sang chọn nét. Checkpoint `runs_colab/e122/`.
- 2026-11-18: F178. Hậu kỳ dùng cạnh E122 (`hvac_faces.edge_objects`, `faces_eval --edge-group`): F2 object không tăng (mặc định 0,835 / 0,532); chạy điểm 24 trang GT trên CPU bị chặn theo quy tắc, tham số chốt trước.
- 2026-11-18: F179–F180. Lỗi Elbow / Tee user chỉ trong app: khối có nhưng bộ phân loại khối gọi "none". Nét của object dừng ở góc: gán theo cạnh gần nhất (`assign_objects(by_edge=True)`, `segment_objects`), viewer cắt nét object đang chọn theo viền; nhãn / bộ chấm giữ luật cũ.
- 2026-11-18: F181–F183. Luật khối nối bác bỏ (train 0,770 → 0,756); model thuộc trang train (0,993 / val 0,933); OpenStroke32: augment đổi vùng giữa trang (`paste`), thẻ, test. User 2026-11-18: agent toàn quyền nghiên cứu, user góp ý và chạy Colab.
- 2026-11-18: F184–F185. E123 vùng xám, E124 bác bỏ (chỉ giúp Viewer); rò đặc trưng trang khi trộn; sửa `feature_drop` khi fine-tune; OpenStroke33 (nhóm `context`), thẻ, test.
- 2026-11-19: F187. Bộ FIRE `fire1` (11 trang GT, 0 Viewer): 3.891 / 3.898 Line có nét phủ ≥ 50 %, nhưng chỉ 69,7 % Line sở hữu nét (item chạy qua nhiều Line, như F186). Test `tests/test_fire1.py`. Chưa train.
- 2026-11-19: F186–F187. Đánh giá kiến trúc: 64 % chiều dài true do item vẽ nhiều object; mảnh nét cắt tại góc / chỗ chạm sạch (0,1 %). OpenStroke34: đầu mảnh + lan độ tin cậy, dataset e12, test. User: agent toàn quyền nghiên cứu; dataset FIRE dựng ở phiên riêng.
- 2026-11-19: F189. Phát hành 0.34.0 (OpenStroke34). Trang val e12 dựng lại từ nét E122 chọn (bỏ nhãn val khỏi đầu vào), trần 0,974 / 0,943; chạm chỉ tính đầu mút (thêm test); E127 khởi tạo từ E125.
- 2026-11-19: F190. E125 / E126: đầu vào strict và trộn trang không giúp trang GT (P giảm); chờ val_scores chấm F2 object. E127 dùng `e125_strict`.
- 2026-11-19: F191. F2 object in thẳng trong log train (mỗi epoch + cuối run, `openstroke/object_eval.py`), user chỉ cần gửi log; F2 object qua logic AI_Takeoff vẫn cần val_scores.
- 2026-11-19: F188. Bộ nét mảnh `thin1` (365 trang: 115 GT + 250 Viewer), khử trùng theo đầu mút (≥ 0,95), nhóm split ≥ 0,7; nhãn Viewer phủ 75,8 % ống GT. Test `tests/test_thin1.py`. Chưa train.
- 2026-11-19: F192. E125 / E126 F2 object: không vượt E122 (đầy đủ 0,826 / 0,811 so với 0,835); E127 khởi tạo từ E122.
- 2026-11-19: F193. E127: H141 bác bỏ; sửa chọn best khi có đầu mảnh (0.34.3); bảng chẩn đoán mảnh trong log; E127b từ E122 để đọc chẩn đoán.
- 2026-11-19: F194. E127b: H141 bác bỏ lần hai (mảnh 0,563 / 0,500); bảng chẩn đoán chỉ ra lớp, mảnh ống, cạnh đều yếu.

- 2026-11-19: F196, đăng ký H142 rồi chấm lại điểm lưu E122 và E120. API predict_payload(group_strokes=True) trả instance_id theo shape. Đã kiểm trên điểm E122 thật; chưa chạy model/test CPU. H143 chưa có kết quả, chờ replay E127b từ Drive.

- 2026-11-19: F197, log E127b thực tế ở e127b_pieces_e1222. Theo yêu cầu mới chuyển sang v35, không chạy test/model local. E128 in điểm vùng trên train3/val, và F2 end-to-end khi tự sinh mảnh ở best checkpoint; chưa có log GPU.

- 2026-11-19: F198, nhận log E128 đủ 10 epoch. Ghi F2/P/R theo trang/lớp, kiểm kê nhãn GT train và bổ sung replay trần sinh nhóm từ điểm lưu. Không chạy model/test local.

- 2026-11-19: F199, đổi hướng sang fine-tune E114 chỉ chọn nét. Doc214 chiếm khoảng 47% cửa sổ GT train trước cân bằng. Chuẩn bị một biến lấy mẫu PDF và mốc epoch 0, chưa chạy GPU.

- 2026-11-20: F200, log E129 xác nhận cân bằng đúng 10%/PDF nhưng chưa tăng F2 nét. Chuẩn bị so E114 với last.pt cùng 13 trang và ngưỡng. Không train thêm trước khi có số trang lạ.


- 2026-11-20: F201, log chấm cặp E114/E129 epoch 5 trên 13 trang, TTA ×1, ngưỡng 0,20. GT 0,910 → 0,899 và Viewer 0,768 → 0,752 F2 nét. Giữ E114, chưa chấm hậu kỳ E129.

- 2026-11-20: F202, mở E130 theo user. Probe điểm lưu xác nhận nối bù đại trà hại F2, trần hiệu chỉnh hai chiều tăng 0,139 Viewer. Triển khai v36 và lệnh Colab 10 epoch. Chưa train.

- 2026-11-20: F203, E130 chạy đủ 10 epoch, best 3. Thêm lệnh chấm cặp E114/E130 và xuất điểm dùng cho cùng hậu kỳ. Giữ E114 triển khai đến khi có F2 object.

- 2026-11-20: F204, log chấm cặp E130 best epoch 3 TTA ×1, ngưỡng 0,20. F2 nét GT5 0,910 → 0,914; Viewer8 0,768 → 0,768, recall 0,832 → 0,815 và AP 0,691 → 0,652. Nối chấm cặp vào cuối trainer GT-only, lưu báo cáo và điểm nét, F2 object chờ hậu kỳ AI_Takeoff.

- 2026-11-20: F205–F208, phân tích từ điểm lưu E114. H147/H148 khép vùng không qua pilot. User chuyển trọng tâm về kiến trúc model, không sửa app. F207 cửa sổ và đường con rời không giải thích lỗi; trần vách song song +0,072 F2 nét Viewer. F208 định lượng motif đổi chiều train–val. Mô tả ứng viên nét có hướng và điều kiện trước GPU trong docs/HVAC_STROKE_ARCHITECTURE.md.

- 2026-11-20: H149 / E131, user yêu cầu mã kiến trúc để chạy Colab. Triển khai nhánh hợp nhất ảnh và vector theo từng đoạn ngay trong model. Đăng ký kỳ vọng và tiêu chí trước GPU. Kiểm cú pháp và CLI, không train hay infer CPU local.

- 2026-11-20: F209, E131 hoàn tất 10 epoch Colab. Train3 F2 0,911 → 0,937 ở cùng ngưỡng 0,20 nhưng mean PDF val tối đa sau update 0,905, dưới E114 0,906. best.pt là epoch 0, cùng F2 GT5 0,910 và Viewer8 0,768. Chưa đo last.pt trên Viewer và chưa có F2 object.

- 2026-11-20: F210, probe điểm E114 e12: lỗi nét trái dấu cùng kiểu trong 32 pt có trần Viewer +0,067 F2 nét, toàn trang +0,196. Hướng xét cặp khó GT-only để học phân biệt hình học trước logit. Chờ kết quả Viewer E131 last.pt, chưa mở run train mới. Xem docs/HVAC_STROKE_ARCHITECTURE.md.

- 2026-11-20: H150/E132, theo yêu cầu chỉ trao đổi log, triển khai rank loss GT-only và chấm tự động checkpoint thực sự đã học. Giao thức cố định và tiêu chí pilot ghi trước. Giữ e12, chưa có số E132.

- 2026-11-20: F211, ghi log E132 đủ 10 epoch và chấm tự động best_finetuned.pt epoch 10. 183.520 cặp vào loss; GT macro F2 −0,0206, Viewer micro F2 −0,055 và AP −0,089. Dừng H150, giữ E114; ưu tiên chẩn đoán trần theo từng nút thắt ở metric object trước version mới.
- 2026-11-23: F213. Framework train nét mảnh: giao thức theo dataset, sửa thừa hưởng `modes=hvac` từ E114 (lọc hết trang FIRE), F2 object trang FIRE, chọn best theo nhóm GT; lệnh EF1 / EF2 trong `docs/THIN_LINE_TRAINING.md`.
- 2026-11-24: F219–F224. Làm sạch toàn bộ 176 trang Viewer (`e13_v2`), đánh giá lại E114–E126 và nhận log + `val_scores.npz` của `E140`–`E142`: `E141` đạt F2 nét `0,948` Viewer8 / `0,929` GT5 và `PureObj(mx)` `0,8165 / 0,8053`. Sửa `run_app.bat` 1 dòng đường dẫn model kiểu OpenOBB.
- 2026-11-24: F225. Hoàn tất Pha 1 (`datasets/e13_v3`, tách 752 cụm train + giải Concentric/Eccentric Reducer), Pha 2 (`hvac_faces` v2 30 đặc trưng + sửa `taper` + `fg_union`, refit trên 188 trang train `e13_v3` → `E141` nhảy `0,8471 GT5 / 0,6748 VW8`, 0 GPU), Pha 3 (`OpenStroke41` `GroupClsHead` + `select_by=object`, `docs/OPENSTROKE41.md`, H162–H164, 37/37 test pass, chờ train GPU), và Luồng 3 (`openstroke/line_decoder.py` FIRE/PLUMBING Oracle `0,9936 / 0,9467`, 16/16 test pass).
- 2026-11-24: F226. Gộp tối ưu tốc độ bước 2–4 (không đụng bước 1, 0 giảm accuracy): tiền xử lý `2,9×` (`36,1s → 12,4s` trên 215k nét), infer `1,56×` (+ `2×` sửa lặp `WindowPool` CPU + giảm VRAM đỉnh `ImageBranch` `12,9 → 0,5 GB`), hậu kỳ `2,0–2,5×` (`_caps 12,6×`, `graph_faces 7,3×`, `stroke_instances 3,0×`).
- 2026-11-24: F227. Kiểm toán toàn diện dữ liệu FIRE/PLUMBING: nhãn web Viewer #38 sạch (~98 % khớp GT); sửa 3 lỗi pipeline đồng bộ (`line_edges` bị bỏ qua làm rơi 47,1 % cạnh ống nhánh, 2 khung `obb` gán nhầm `line1`, lọc `stray < 10 %` xóa mất lớp ống dùng chung sơ đồ 3D trên 4 trang GT + 16 trang Viewer) → build **`datasets/thin2`** (`openstroke_thin2_data.zip`, 717 MB, 404 trang): `viewer_vs_gt` nhảy `R 0,758 → 0,962`, `P 0,930 → 0,974` (`103/105` trang cùng bản vẽ ≥ 0,95 cả R/P, median `1,000`), pass 48/48 test.
- 2026-11-25: F228. Chẩn đoán PDF lạ `0875-MVAC-CT2-300`: `E141` bắt ~95 % `JRP-MVAC-EAD` (`width=0,84 pt`) nhưng sót 98,3 % `JRP-MVAC-FAD` (`width=0,00 pt` hairline, cùng hình học, toàn trang đen tuyền) do `0/201` trang `e13_v3` có ống lẫn `0,00 / >0` và `restyle_mode=order` giữ nguyên thứ tự độ dày/độ sáng. Thêm `restyle_mode=robust` (random độ dày theo nhóm gồm `0,00 pt` hairline + phẳng độ dày + toàn trang đen tuyền giữ wipeout trắng) và cập nhật lệnh `E144` / `ef2_thin2`.
- 2026-11-25: F229. Ghi kết quả thật `E144` (`OpenStroke41`, `restyle_mode=order` trước `815870d`, best ep 14, TTA ×8): F2 nét kỷ lục **`0,941`** (`GT5 0,933 / VW8 0,947`, 13/13 trang ≥ `0,917`), `PureObj(mx)` **`0,820 / 0,818`** (`vw_62b1_p3 0,545 → 0,818`), **`6cls` thuần model `Viewer8 = 0,747`** (phá trần Oracle `0,718` của `hvac_faces` v2; `Chân rẽ 0,525 → 0,695`!), `GT5 = 0,724` do nút thắt duy nhất `Concentric Reducer` (`R 0,221`, thiếu đặc trưng độ thon & topo T/đầu ống). Giữ `0875-MVAC-CT2-300` ngoài train làm test mù.
- 2026-11-25: F230. Giải phẫu `E144 val_scores.npz`: lỗi duy nhất là `99 GT5 + 71 VW8` Reducer bị đoán sang `Chân rẽ` (lệch prior `6,2×`). Ghép **Reverse Hybrid `M1`** (`hybrid_group_objects`, 0 GPU, 0 logic AI_Takeoff) đạt kỷ lục mới **`GT5 = 0,8352 / Viewer8 = 0,7626` (`MEAN = 0,7989`, 8/13 trang `0,804–0,900`, `Chân rẽ VW8 = 0,705`, `Concentric Reducer = 0,719/0,681`)** và nối trực tiếp vào `app/hvac_app.py`. Sửa `group_class_weights` sang đếm số object (tương thích `E144`) cho lượt cuối `E145` kèm `restyle_mode=robust`.
- 2026-11-25: F235. Sửa hậu kỳ tổng quát `hvac_faces` (`faces_first_hybrid` khôi phục `Tee` 11/11 trên `UAT_clean`, `drop_isolated_fittings` xóa 0/3.259 GT, C-vector hóa tăng tốc `2,2×` toàn val `50,7s → 23,2s` & `5,1×` `0875` `8,92s → 1,75s`, `GT5 0,8553 / VW8 0,7714 / Mean 0,8134` `rule_nl`, `A5` không đánh đổi nét liền `GT5 0,8858 vs 0,8846` polygon IoU, `MB TH4 0,9919`, warm-load `faces_classifier` trong `hvac_app`). Triển khai **`OpenStroke42`** (`docs/OPENSTROKE42.md`, `H165`/`H166`): vá rò rỉ `layer=label` trong `fg_swap`/`region_swap`, `feature_drop=strict`, `viewer_clean_iso`, `sparse_bg`/`neg_boxes`, `StrokeContext` + `facing_edges` (`n_kinds=16` zero-init). 83/83 test pass; chờ log GPU `E146`.
- 2026-11-25: F236. Chấm đầy đủ `E146` (`e146_os42_ood`, best ep 12, TTA ×8): lập kỷ lục mới trên **`GT5`** (`faces_first_hybrid DIRECT 0,8406 → 0,8603 @0,80`, `RULE_NL 0,8591`, `6cls 0,7684`, `PureObj mx 0,8302`, 5/6 lớp `VW8` tăng, F2 nét `VW8 0,953`, `0875` cứu thêm `+14` Reducer & `-71` mặt côn miss), nhưng **bác bỏ tổ hợp gộp H165** vì `strict + sparse_bg` làm nổ FP khung tên `doc000200` (`0 → 19.137 pt`) & hộp đôi `0875` (`51 → 142` object cô lập) và `viewer_clean_iso` làm tụt `VW8 Chân rẽ` (`0,752 → 0,650`, TB `rule_nl 0,8134 → 0,7952`). Đăng ký `H167` (`E147`): cô lập thuần `StrokeContext + facing_edges` + vá `fg_swap` (giữ `feature_drop=layer_stats`, tắt `strict`/`sparse_bg`/`neg_boxes`/`viewer_clean_iso`). Chờ log GPU `E147`.
- 2026-11-25: F237. Hậu kỳ HVAC v4 tổng quát (`hvac_faces.py` + `hvac_viewer.html` + `tests/test_hvac_faces.py`): sửa `three_ways` (`nb>=3 and cusps>=1`), `_merge_symbol_triangles` (cứu 34 `Chân rẽ vuông tròn` vỡ xuyên item), khử đa giác xếp đè (`nest70 76→63`), `_curved_ink_faces` cục bộ (`35 pt`), bảo vệ `fp_veto` cho ống nét đứt `score>=0,85`, sửa `segment_objects` chống lòi nét (`-57%` bleed) + hiển thị đa giác mượt không nham nhở → tăng 18/18 thước đo trên cả `E145` (`DIR 0,8130 / RNL 0,8164 / POLY 0,8235`), `E146` (`0,8089 / 0,8004 / 0,8075`), `E144` (`0,8076 / 0,8041 / 0,8150`), giữ `MB TH4 0,9919` & `UAT_clean 11/11 Tee`. Chấm `E147` (`H167` bác bỏ): chứng minh `facing_edges` gây tụt cụm `Viewer8` (`mx 0,830→0,786`) và tăng hộp cô lập `0875` (`49→83–92`); sửa `trainer.py` `select_by=object` ghép `0,5·stroke_f2 + 0,5·obj_f2`. Giữ **`E145` + hậu kỳ v4** làm mốc sản phẩm tốt nhất.
- 2026-11-25: F238. Triển khai **`OpenStroke43`** (`docs/OPENSTROKE43.md`, `H168`/`H169`): giữ nguyên đồ thị `g3` sạch & 100 % trọng số `E145` (loại bỏ vĩnh viễn `facing_edges`, `strict`, `sparse_bg`, `viewer_clean_iso`), chỉ cộng thêm `StrokeContext` (`+14K` zero-init), vá `fg_swap`, `neg_boxes=0.35` v2 (4 họ ký hiệu CAD phi-ống không mập mờ gồm hộp đôi `op=[4,0,0,0]`, miệng gió chéo X, louver, dải đôi + mũi tên hướng gió; tính lại toàn bộ 6 đặc trưng `cKDTree` + donor `style`/page-stats → 0 lối tắt dưới `feature_drop=layer_stats`), `lr0=0.0005, warmup_epochs=1.0`, và `select_by=object` ghép. Đã test CPU + kiểm nạp `E145` thật; chờ user chạy Colab `E148`.
- 2026-11-25: F239. Vá 3 lỗi hiển thị & khoảng trống kẹt từ ảnh test thực tế: (1) `hvac_viewer.html` tô từng đa giác độc lập `polyFills` xóa 100 % lỗ trắng CW/CCW ở 62 cặp ống giao cắt; (2) click chọn object highlight đúng theo `L.sInst` (`segment_objects` v4), và F239b giới hạn `in_ok` trong `segment_objects` chỉ cho `Chân rẽ` / `Reducer vuông tròn` (bỏ nét hatch chéo bên trong `Duct`/`Elbow`/`Reducer`/`Tee`); (3) `hvac_faces._drop_curved_elbow_voids` loại khoảng trống kẹt giữa 2 `Elbow` rời (`25/25` test pass, `E145 RNL 0,8164`, `E146 DIR 0,8090`).
- 2026-11-25: F240. Đánh giá đầy đủ `E148` (`OpenStroke43`, `H168` đạt một phần: kỷ lục F2 nét `0,944`, sạch khung tên `doc000200 P 0,832`, OOD `0875` giảm `*G_obj 52→40 -23 %` & `EAD med 2,7×` trong khi `*D_rec +0,9 %`, `GT5` kỷ lục `0,8636` v4 / **`0,8712 RNL`** v5, nhưng `VW8 Chân rẽ` cô lập giảm nhẹ do `neg_boxes=0.35`) + nâng cấp Hậu kỳ HVAC v5 (`end_taper`, `l_elbow`, `cid_rd`, lọc `Reducer` vi mảnh, `_tag_square_to_round` nhận hậu tố `Chân rẽ vuông tròn` `F1=0,981` & `Reducer vuông tròn` đặc hiệu `98,3 %` không cần layer, clip click highlight trong `hvac_viewer.html`): tăng 12/12 thước đo trên cả 4 model (`E148@.65 DIR 0,8211 / RNL 0,8212 [GT5 0,8712] / POLY 0,8273`; `E145@.70 DIR 0,8202 / RNL 0,8235 / POLY 0,8314`; `MB TH4 0,9919`; `UAT_clean 11/11 Tee`; `26/26` test pass).
- 2026-11-25: F241. Kiểm toán mù OOD `10.-VNG-2 [12].pdf` phát hiện `StrokeContext` (`E148`) làm nổ `3,08×` bàn ghế `VD T1_dwg` & `+105 %` hộp `EAD` trên `0875` → bác bỏ `StrokeContext`; kiểm chứng trực quan Viewer cùng user → giữ nguyên `JRP-MVAC-RAG` (`0874-MVAC`), dựng `datasets/e13_v4` + `score_pack_v4_val` (`tools/build_e13_v4.py`, dọn `986/73.226` object đứng rời phi-tuyến trên 176 Viewer, 25 GT giữ nguyên); nâng cấp Hậu kỳ HVAC v6 (`_merge_mitered_square_elbows` đưa `GT25 Elbow vuông` `0,422→0,523`, kết nối tuyến MEP `pad=3,5 pt`, `_apply_cad_noise_guardrails`: `E148@.65 v4_pack DIR 0,8240 / RNL 0,8216 / POLY 0,8331`; `VNG-2 VD_T1_FP 128→48 -62,5 %`; `0875 EAG 47→13 / 36→7`, `iso 19→7 / 39→7`; `UAT 11/11 Tee`); triển khai **`OpenStroke44`** (`docs/OPENSTROKE44.md`, `H170`/`H171`: từ `E145` + `img_cad` `CADStem` 2048px + `graph_topo` `g3` + `rel_attn=4` + `neg_boxes` v3 6 họ + bảo toàn thứ bậc độ dày trong `restyle_robust`; `50/50` pytest pass; chờ GPU Colab `E149`).
- 2026-11-25: F242. Hoàn tất kiểm toán trực quan **100 % từng trang (`176/176` trang Viewer HVAC)** thay cho bộ lọc quy tắc (`tools/apply_visual_audit_v4.py`): `25` GT gốc nguyên vẹn 100 %; dọn `2.216/73.226` (`3,03 %`) object lỗi (`1.132` nhiễu phi-ống `label=0` + `1.084` đa giác đường nối 1D ảo gộp về ống kề giữ `1.180` nét khớp `label=1`), cứu bằng mắt `530` ống thật (gồm `JRP-DUCT-RAD` ống hồi chữ L & `RFR-MVAC-PAU`), sửa lớp `2.775` object (`Concentric Reducer +69,2 %` `3.684→6.235` trên 114 trang & 7 tầng UOA II). Đóng gói **`datasets/openstroke_e13_v4_data.zip` (`205` file, `721,9 MB`)**; đối chứng Hậu kỳ v6 trên `score_pack_v4_val` sạch bằng mắt (`92/1.937` polygon `VW8` sạch + `4` sửa lớp): `E145@.70 DIR 0,8227 / RNL 0,8238 / POLY 0,8386`, `E148@.65 DIR 0,8293 / RNL 0,8264 / POLY 0,8389`. Chờ user tải `openstroke_e13_v4_data.zip` lên Colab (dùng `cache=/content/os44/cache` mới) và chạy `E149`.
- 2026-11-26: F243. Đánh giá đầy đủ `E149` (`OpenStroke44`, 15 ep, `0,69 h`, best ep 15, TTA ×8): lập kỷ lục toàn dự án về nét (`all 0,945`, `doc000200 P 0,874`), thuần model (`mx 0,833/0,836`, `6cls 0,768/0,780`) và `GT5` (`DIR 0,8689 / RNL 0,8750 / POLY 0,9023`, 5/5 trang `0,883–0,924`, `UAT 11/11 Tee`), nhưng **bác bỏ tiêu chí OOD cứng của `H170`** (`VNG-2 VD_T1_dwg raw 9.499 > 6.282 pt`, `0875 *G raw 3.192 > 1.400 pt`, `VW8 Chân rẽ -0,039` khu trú `-29` cái ở `VIAS TOWER`). Bác bỏ `new_clf4` refit (tụt `GT5 CRed 0,855→0,738`), giữ `models/hvac_faces.joblib`. Nâng cấp Hậu kỳ HVAC v6c (`openstroke/hvac_faces.py`, `thin_gate_v7_safe`: `0` mất TP trên `GT25`/`VAL`/`0875`, cắt `VNG-2 VD_T1_FP 126→74` ở `E149` & `48→36` ở `E145`). Triển khai **`OpenStroke45`** (`docs/OPENSTROKE45.md`, `H172`/`H173`): `graph_topo_v2` (7 chiều: lọc cạnh `g3` đồng nhất `|Δlog_w|≤0,25 & max|Δrgb|≤0,15` + `[rel_width_p90, is_thinner_half]`, bảo vệ `0,00 pt` hairline) + `neg_boxes` v4 (bỏ hộp cổ kín ở Họ 4, thêm dãy bàn `2×2..2×5` mảnh `0,4–0,6×`) + `restyle_robust` `75/20/5`; tái dùng nguyên `openstroke_e13_v4_data.zip` trên Colab; chờ chạy `E150`.
