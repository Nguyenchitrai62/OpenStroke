# Đánh giá model HVAC theo cách app dùng (F297–F299)

User 2026-12-03: có bản số không cao hơn nhưng dùng thực tế tốt rõ (E169 best @0,5), trong khi số đánh giá cho thấy các bản chỉ ngang nhau.
Tài liệu này ghi cách chấm từ nay và giới hạn của từng thước đo.

## 1. Vì sao số cũ không tách được các bản

| Nguyên nhân | Bằng chứng |
|---|---|
| Thước đo OOD theo nét (layer thay thế) đếm cả nét mà hậu kỳ sẽ lọc | Ở mức object, hậu kỳ lọc khoảng 90 % nét thừa đó (F297) |
| Chỉ 13 trang val có nhãn, gần với train | E166–E170: POLY 0,9075–0,9133, mọi chênh lệch so với E166 nằm trong khoảng tin cậy 90 % của bootstrap theo trang (F299) |
| IoU 0,5 dễ: object thiếu cạnh vẫn tính đúng | POLY ở IoU 0,75 đi song song POLY 0,5 (thấp hơn khoảng 0,01), không thêm thông tin phân biệt |
| Recall thay thế theo layer trên OOD không tin được | MB TH4 là trang train có GT, nhưng recall thay thế chỉ 0,15–0,16: bản đồ layer không khớp |
| Khác biệt thật giữa các bản nằm ở object nhỏ | Hai bản trùng nhau ở mọi object lớn; chỗ khác nhau toàn là object < 300 pt² (F299) |

## 2. Bộ chấm

1. **`tools/select_by_product.py <run>`** chọn epoch và ngưỡng triển khai theo POLY trên Val13 (điểm TTA ×1 trong `epochs/`, như app),
   ghi `product_deploy.pt`.
2. **`tools/eval_product.py`** so các bản trên Val13 cùng hậu kỳ với app:
   - `POLY50` / `POLY75`: F2 polygon có xét lớp, ở IoU 0,5 / 0,75.
   - `FULL`: tỷ lệ object GT (≥ 2 nét) có ≥ 95 % nét nằm trong **một** object dự đoán đúng lớp, tức đủ cạnh sau hậu kỳ.
   - `FPobj` mỗi trang, trang tệ nhất.
   - Bootstrap ghép cặp theo trang so với bản tham chiếu: `P(better) ≥ 0,90` mới là cải thiện thật; 0,10–0,90 là nhiễu.
3. **`tools/eval_ood_objects.py`** chấm OOD ở mức object sau hậu kỳ: số object, object thừa (≥ 50 % chiều dài trên layer nền), recall thay thế.
   Chỉ dùng để thấy lỗi lớn (ví dụ vạch ô đỗ xe thành object); recall thay thế không tin được (mục 1).
4. **`tools/ood_ab_review.py review`** cho bản vẽ chưa có nhãn: chạy hai bản như app, chỉ lấy object một bản có mà bản kia không (cùng lớp,
   IoU 0,5), ghi `review.html` mỗi chỗ khác một ảnh (A đỏ, B xanh, vùng khác vàng) với 4 nút: A đúng / B đúng / cả hai sai / không rõ.
   Bấm xong, "Tải kết quả" lưu `decisions.json`; `tools/ood_ab_review.py score decisions.json` in số object đúng / sai mà mỗi bản có thêm.
   Đây là cách duy nhất hiện có để đưa đánh giá bằng mắt của user thành số trên bản vẽ lạ.
5. `tools/eval_ood_hvac.py` (mức nét) chỉ còn để chẩn đoán.

## 3. Quy trình cho mỗi run mới

1. `select_by_product.py` → epoch / ngưỡng triển khai.
2. `eval_product.py` so với bản đang dùng; báo POLY50, FULL và `P(better)`.
3. `eval_ood_objects.py` trên các trang OOD: không có object thừa lớn mới xuất hiện.
4. Nếu (2) nằm trong nhiễu: `ood_ab_review.py review` giữa bản mới và bản đang dùng, user chấm `review.html` (thường 10–15 phút),
   rồi `score`. Đổi model của app khi A/B nghiêng rõ về bản mới.

## 4. Số hiện có (2026-12-03)

Val13, mỗi bản ở ngưỡng tốt nhất (điểm TTA ×8 của best / last):

| Bản | ngưỡng | POLY50 | POLY75 | FULL | FPobj / trang | so với E166: POLY50 / FULL, P(tốt hơn) |
|---|---|---|---|---|---|---|
| E166 best | 0,70 | 0,9133 | 0,9043 | 0,679 | 46,7 | — |
| E167 last | 0,70 | 0,9127 | 0,9030 | 0,683 | 45,5 | −0,0007 (0,36) / +0,004 (0,62) |
| E168 best | 0,50 | 0,9075 | 0,8967 | 0,680 | 53,2 | −0,0059 (0,01) / +0,002 (0,54) |
| E169 best | 0,70 | 0,9102 | 0,8996 | 0,693 | 44,8 | −0,0032 (0,17) / +0,015 (0,71) |
| E169 best | 0,50 | 0,9071 | 0,8969 | **0,705** | 51,9 | |
| E169 last | 0,50 | 0,9097 | 0,8992 | 0,687 | 50,0 | −0,0035 (0,06) / +0,009 (0,62) |
| E170 best | 0,70 | 0,9099 | 0,8987 | 0,690 | 47,3 | −0,0034 (0,04) / +0,012 (0,66) |

- Chỉ khoảng 68–70 % object nhiều nét được dựng đủ trong một object sau hậu kỳ: đây là lỗi lớn nhất còn lại, đúng lỗi user thấy.
- E169 @0,5 có `FULL` cao nhất (0,705) nhưng khoảng tin cậy rộng (±0,04): 13 trang không đủ để khẳng định.
- A/B E169 best @0,5 với E166 @0,7 trên 7 trang OOD: 174 chỗ khác nhau, đều là object nhỏ. Ví dụ trên 0875, E166 vẽ thêm 105 object,
  phần lớn là mảnh `Chân rẽ` vài pt² và hộp ký hiệu van; E169 vẽ thêm 17.
- **User chấm A/B mù (F300, 87 câu):** E169 @0,5 tốt hơn 32, E166 @0,7 tốt hơn 40, như nhau 15 (p = 0,41, không bên nào thắng chung). 0875: E166
  thắng 18 / 4 (p = 0,004) vì E169 dựng object trên hộp lưới / nối mềm ở cửa quạt; MB TH4: E169 thắng 5 / 0. Hai model mạnh ở bản vẽ khác nhau.
