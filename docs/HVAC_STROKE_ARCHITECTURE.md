# Nghiên cứu kiến trúc model bắt nét HVAC

## F207. Tín hiệu hình học còn thiếu sau E130

E114 là đối chứng ảnh + vector không layer. Model trả một xác suất trên shape của PDF. E129 giảm F2 nét Viewer từ 0,768 xuống 0,752. E130 giữ 0,768 và giảm AP, recall. E130 đọc một lượt hàng xóm có xác suất E114 ≥ 0,20 rồi sửa logit từ embedding đã đóng băng. Trong E114, ShapeEncoder đọc 16 mẫu độ dài cung qua PointNet, nhánh ảnh lấy trung bình đặc trưng FPN tại các mẫu, và các shape được xếp cửa sổ theo tâm.

CADSpotting dùng điểm dày theo đường primitive rồi gộp về primitive. GAT-CADNet mã hóa hình học tương đối giữa primitive. Hướng xét là giữ nhiều vị trí trên một nét đủ lâu để đọc ngữ cảnh ngang qua vách và dọc theo đầu nối, rồi gộp về một xác suất trên shape để chạy cùng hậu kỳ đối chứng. Không dùng layer, tập CAD ngoài, bộ giải mã instance hay mã và trọng số của các bài. [CADSpotting](https://www.sciopen.com/article/10.26599/CVM.2026.9450573?issn=2096-0433) · [GAT-CADNet](https://arxiv.org/abs/2201.00625)

Đăng ký probe trước. E114 TTA ×8, ngưỡng 0,20, cùng 13 trang e12 hvac10b phát triển. Dùng đúng payload IDs đã chấm. Với mỗi kiến trúc giả định, dựng tập nét có tín hiệu mà nó có thể khai thác và sửa dự đoán lý tưởng chỉ trong tập đó. Trần cơ hội F2 nét gồm ba nhánh độc lập: (A) vách song song có chồng chiều dài ít nhất 50% trên vách ngắn, tính trên cạnh đối diện kiểu 8 của E130, không cổng E114; (B) primitive thuộc một object mà các primitive đồng object không vào trọn bất kỳ cửa sổ 65.536 token với stride 50%; (C) shape có điểm gián đoạn bút trên 1 pt bị gộp trong cùng token. Điều kiện (B) chỉ dùng nhãn làm oracle để đo giới hạn của cửa sổ. Đo train–val AI_Takeoff riêng trên điểm TTA ×1 cùng ngưỡng, macro theo PDF. Phiên này không chạy model hay fit thêm.

Chỉ xét nhánh cho trần tăng ≥0,10 trên Viewer và chẩn đoán train–val phù hợp để mở version mới. Tiêu chí cuối là F2 object trên dữ liệu giữ ngoài huấn luyện, so với E114 qua cùng hậu kỳ. 8 trang Viewer có nhãn một phần, chỉ dùng chẩn đoán.

### Kết quả F207

| Sửa lý tưởng theo vùng có tín hiệu | GT5 F2 nét | Viewer8 F2 nét | Δ Viewer8 |
|---|---:|---:|---:|
| E114 tại 0,20 | 0,9112 | 0,7761 | — |
| A. Có đoạn song song đối diện | 0,9267 | 0,8482 | +0,0721 |
| B. Object không vào trọn cửa sổ | 0,9113 | 0,7788 | +0,0027 |
| C. Shape có các đường con rời | 0,9124 | 0,7764 | +0,0003 |
| Hợp A, B và C | 0,9280 | 0,8485 | +0,0724 |

A cao nhất ở vw_2f3d p4 (0,7467 → 0,9420) và vw_579f p2 (0,7260 → 0,9169). Hai trang vw_62b1 chỉ tăng 0,0296 và 0,0465. Đồ thị đối diện hiện tại không đủ bao phủ để xem một nhánh chỉ nhận cặp vách như giải pháp chung.

TTA ×1, ngưỡng 0,20, riêng AI_Takeoff. E114 trên 19 trang train đã thấy, gom 10 PDF: F2/P/R micro 0,9259/0,7941/0,9659, mean PDF 0,9429, PDF thấp nhất 0,7673. GT5 validation: 0,9097/0,8271/0,9329, mean PDF 0,9056, thấp nhất 0,8848. Chênh lệch mean PDF 0,0373, thua chính ở recall. Đồng thời precision tổng train thấp hơn validation. Số này không đủ để quy toàn bộ lỗi cho thiếu capacity hoặc suy giảm precision trên PDF lạ. Mở rộng window và xử lý đường con rời là ưu tiên thấp.

## F208. Kiểm tra khái quát hóa của ngữ cảnh vách và đầu nối

Đặt trước tiêu chí. Trên điểm TTA ×1 của GT train và GT val, cùng nhóm điểm 0,01 ≤ p < 0,20, đo tỷ lệ chiều dài dương khi có cặp vách song song và khi hai vách có cùng láng giềng chạm đầu hoặc giao T. Đặc trưng chỉ từ hình học không layer. Đo chênh tỉ lệ dương so với nhóm không có tín hiệu và tỉ lệ nét dương bị bỏ sót có tín hiệu. Tín hiệu ứng viên phải cùng chiều, hơn ít nhất 15 điểm phần trăm ở cả hai split, và phủ ít nhất 10% chiều dài dương bị bỏ sót trên GT val. Báo thêm ở nhóm 0,20 ≤ p < 0,80 để xem nguy cơ gọi nền là ống. Đây là chẩn đoán phân biệt nét, không fit classifier và không đổi kết quả F207.

### Kết quả F208

Tỷ lệ nét dương tính theo chiều dài cùng nhóm xác suất. Các cột hình học loại trừ lẫn nhau.

| Split, xác suất E114 | Không có vách đối diện | Có vách, chưa thấy đầu nối chung | Có vách và đầu nối chung |
|---|---:|---:|---:|
| GT train, 0,01–0,20 | 2,6% | 6,0% | 4,9% |
| GT val, 0,01–0,20 | 3,9% | 6,4% | 4,7% |
| GT train, 0,20–0,80 | 25,5% | 25,8% | 56,7% |
| GT val, 0,20–0,80 | 38,6% | 18,4% | 11,0% |

Tín hiệu vách phủ 18,8% chiều dài nét dương bị bỏ sót ở GT val, và tín hiệu vách có đầu nối chung phủ 7,3%. Mức phân biệt ở dải điểm thấp thiếu xa mốc 15 điểm phần trăm. Ở dải điểm giữa, quan hệ vách + đầu nối chung đổi dấu khi qua PDF validation. Bác bỏ việc dùng riêng motif vách/đầu nối để quyết định nét hoặc làm cổng cứng. Đồ hình tương tự xuất hiện trong nét nền; cần thêm ngữ cảnh khác để phân biệt.

## Kiến trúc ứng viên, thiết kế chưa triển khai

**Giữ biểu diễn đoạn có hướng đến bước hợp nhất ảnh và vector.** E114 thực ra đã lấy mẫu dọc nét, nhưng gộp ảnh theo trung bình và vector theo max/mean trước khi thân mạng đọc ngữ cảnh. Nghiên cứu tiếp nhánh lấy mẫu FPN có hướng theo từng đoạn tại chỗ, rồi gộp về đúng shape. Từ VecFormer lấy ý tưởng giữ các đoạn liên tục cùng hình học đoạn. Từ GAT-CADNet lấy mã hóa tương đối. Từ CADSpotting lấy điểm đặt mẫu theo độ dài cung. Giữ CNN và đầu nhị phân E114. Các kỹ thuật phân instance ở ba bài và việc nhân toàn bộ point cloud qua PTv3 nằm ngoài ứng viên này. [VecFormer, NeurIPS 2025](https://openreview.net/pdf/85479f6eb8dde3e260ef124bc0eb56154e4e1e87.pdf) · [CADSpotting](https://www.sciopen.com/article/10.26599/CVM.2026.9450573?issn=2096-0433) · [GAT-CADNet](https://arxiv.org/abs/2201.00625)

1. Lấy vài vị trí cách đều độ dài cung trên từng nét, giữ tiếp tuyến và vị trí chuẩn hóa trên nét. Với đường cong dùng tiếp tuyến cục bộ, dùng dấu ngắt giữa các đoạn rời. Lấy đặc trưng FPN tại nét và hai phía theo pháp tuyến ở vài mức cự ly.
2. MLP dùng chung đọc các vai trò dọc và ngang tại từng vị trí. Gộp hai phía đối xứng khi đảo chiều nét, rồi mới pool có học về shape. Dùng thông tin vùng ảnh hai phía để phân biệt ống với nét kiến trúc có cùng màu, độ dày hoặc cấu trúc vách.
3. Projection zero-init đưa kết quả vào token trước các block hợp nhất của E114. Mọi shape được đọc ngữ cảnh bất kể điểm E114. Một logit mỗi shape, không có cổng điểm theo hàng xóm. Chi phí lấy mẫu tăng tuyến tính theo số shape và số vị trí, cần đo bộ nhớ FPN theo batch. Thử chiếu kênh trước khi lấy mẫu và gom theo khối để tránh giữ tensor lớn. Không thay kích thước cửa sổ.
4. Khi đủ bằng chứng để mở version, so E114 gốc, fine-tune đối chứng không nhánh mới, và fine-tune có nhánh mới với cùng mức mở trọng số, seed, optimizer, số bước và GT19. Ablation chỉ lấy mẫu trên nét để tách giá trị của hai phía. Chọn checkpoint trên GT val, xem F2/P/R nét từng PDF, sau đó chấm F2/P/R object cùng hậu kỳ theo lớp, trang, độ phủ object có nét. Yêu cầu cải thiện F2 object ≥0,02 ở pilot và không tụt recall trang quá 0,02 là tiêu chí nghiên cứu. Mục tiêu phát hành giữ F2 object ≥0,80 trên test dự án chưa thấy. E114 từng dùng các trang hiện tại để phát triển, nên chưa có số test kín.

F207 và F208 chưa đạt cổng nghiên cứu thường lệ. User sau đó yêu cầu mã để tự chạy Colab. Một pilot có giới hạn đã được triển khai thành E131. Điều kiện, ngân sách và lệnh train nằm trong [OpenStroke37](OPENSTROKE37.md). E131 đã chạy 10 epoch và best.pt giữ epoch 0. E114 là đối chứng, dùng cùng e12.

## F210. Cơ hội học phân biệt nét cùng kiểu sau E131

Đọc điểm E114 trên e12 ở ngưỡng cố định 0,20. Cùng kiểu nghĩa là cùng RGB viền, độ dày và loại nét sau làm tròn như pipeline đặc trưng, không có layer. Dùng nhãn để tìm kiểu có cả nét ống bị sót và nét nền bị bắt nhầm trên cùng trang. Chỉ ở các kiểu như vậy, thay dự đoán sai bằng nhãn để đo trần. Biến thể cục bộ còn yêu cầu tâm hai nét lỗi trái dấu cách nhau dưới 32 pt.

| Điểm lưu | F2 nét E114 | Oracle cùng kiểu, dưới 32 pt | Oracle cùng kiểu trên trang |
|---|---:|---:|---:|
| GT 19 train, TTA ×1 | 0,9259 | — | 0,9949 |
| GT5 val, TTA ×1 | 0,9097 | — | 0,9836 |
| GT5 val, TTA ×8 | 0,9112 | 0,9225 | — |
| Viewer8 val, TTA ×8, nhãn một phần | 0,7761 | 0,8436 | 0,9718 |

Trên Viewer, cặp cục bộ phủ 48,1% chiều dài nét dương bị sót và 13,0% chiều dài bị tính thừa. Xét toàn trang, các kiểu nét có lỗi trái dấu phủ 89,1% và 87,7%. Trần dùng đáp án và chỉ mô tả độ phủ của nhóm lỗi. Nó chưa cho biết model học được bao nhiêu, và không dùng để chọn tham số hay đánh giá F2 object.

Hướng nghiên cứu là dùng điểm của E114 để tìm cặp khó trên 19 trang GT train: nét thật bị chấm thấp và nét nền cùng kiểu bị chấm cao. So hình học/ảnh xung quanh qua một đầu so sánh dùng chung embedding trước logit, giám sát thứ tự trong cặp bên cạnh loss chọn nét. Xét mẫu trong và ngoài cùng một vùng để tránh học mẹo vị trí. Nhãn và kiểu nét dùng để dựng cặp train. Đầu ra inference vẫn là một xác suất mỗi shape. So với cùng backbone và ngân sách fine-tune bằng BCE + Lovász. Chưa mở version, chưa chạy train.

Bước chốt E131 là chấm EMA của last.pt trên cùng 13 trang ở 0,20, TTA ×1. Best.pt tự động thuộc epoch 0 nên chưa có dữ liệu về thay đổi Viewer sau update. Chỉ cân nhắc mở rộng pilot nếu Viewer F2 tăng ít nhất 0,015, recall giữ và GT F2 tụt tối đa 0,01; vẫn cần cùng hậu kỳ chấm object.

Theo yêu cầu tiếp theo của user, E132 đã triển khai thành recipe huấn luyện trên e12. Mỗi epoch in kết quả tại ngưỡng chung; chấm tự động checkpoint đã học tốt nhất đối chiếu E114 ở cuối cell. Xem [thẻ E132](HVAC_HARD_PAIRS.md).

## Sau E132: nguồn nhãn và thiết kế probe object

Trong e12, fold 0 gốc chứa GT5 và Viewer8. Tùy chọn GT-only kiểm metadata nguồn ai_takeoff_gt và digest của đúng GT19 train/GT5 val, nên Viewer không tham gia train, chọn epoch hay ngưỡng của E132. Cuối run, báo cáo đọc bộ chấm riêng từ fold gốc và in theo hai nhóm. Cả 8 trang Viewer có nhãn object trong bộ xuất Labels V1 của Viewer HVAC #19, trạng thái in_progress theo metadata score pack. tools/make_stroke_dataset.py chuyển các vùng object đã có nhãn thành nhãn nét. Một nét ống thật từ object chưa được gắn nhãn có thể bị tính là nét thừa. Chỉ số Viewer là chẩn đoán trên nhãn một phần. Không phải test kín hay GT AI_Takeoff. Chẩn đoán khái quát chính thức dựa vào GT val: E132 hụt 0,0206 F2 macro, dù F2 train3 tăng từ epoch 1 đến 10. Chưa đủ dữ liệu tách overfit, thay đổi phân bố logit và tác động riêng của loss mới. AP Viewer giảm cho thấy lệch ngưỡng đơn thuần không giải thích hết kết quả.

Hướng kiến trúc ứng viên: giữ bộ mã hóa ảnh + vector và score nét E114 làm đầu vào chung. Sinh tập vùng/cụm ứng viên từ đồ thị hình học không layer với đủ độ phủ. Thay đúng một khâu có trần cải thiện đủ lớn:
- Nếu thiếu ứng viên khớp ngay cả với membership và lớp chuẩn, cải thiện bước tạo ứng viên theo hình học, giữ đầu điểm nét và lớp.
- Nếu đủ ứng viên nhưng F2 tăng khi thay membership bằng đáp án, thử một đầu xác định membership: từng vùng chỉ đọc nét lân cận, đặc trưng ảnh và quan hệ véc tơ tương đối, học xác suất nét thuộc vùng. Không lan qua mọi cạnh dương và không ghi đè score toàn trang.
- Nếu ghép đúng mà sai tên lớp, giữ ứng viên và membership, chỉ thay đầu phân loại sau khi gộp embedding của nét thuộc cụm.

Ý tưởng đồ thị primitive và mã hóa quan hệ tương đối tham chiếu [GAT-CADNet](https://arxiv.org/abs/2201.00625). Với HVAC chỉ dùng cạnh nội vùng, không đọc layer và không đưa ma trận liên kết dày cả trang vào model. Chi phí phần membership tỉ lệ số cạnh ứng viên–nét; thông tin ảnh lấy lại từ backbone. Cần đo bộ nhớ trên Colab. Đối chứng giữ nguyên mọi thành phần ngoài đúng bước chọn. Trong F196, chặn nối mâu thuẫn đã giúp E122 từ 0,8097 lên 0,8327 trên GT5 có nét, theo metric chưa tính lớp. F178 cho thấy F2 object qua toàn bộ hậu kỳ không tăng, nên đây là lý do cần chấm riêng từng nút thắt khi đầu điểm, lớp và protocol giống nhau.

Trước khi mở version, cùng một giao thức F2 object trên 3 trang GT train cố định và 5 trang GT val. Giữ đủ cohort và báo F2, precision, recall theo lớp và trang, kèm tỷ lệ GT có ít nhất một nét. Thử thay bằng đáp án từng khâu tạo ứng viên, membership và lớp trong đánh giá, mỗi lượt chỉ thay một khâu. Chỉ triển khai ứng viên học khi chênh trần ≥0,10 và chênh train/val phù hợp với nút thắt. F2 object của E132 chưa đo. Thiết kế này chưa có code hoặc lệnh train mới.
