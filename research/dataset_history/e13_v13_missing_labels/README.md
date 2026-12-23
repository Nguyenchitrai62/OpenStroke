# `e13_v13_missing_labels`: duyệt object nghi thiếu nhãn (HVAC)

**Trạng thái 2026-12-23: xong. Train và chấm HVAC dùng `datasets/e13_v13_missing_labels`** (ZIP `datasets/openstroke_hvac_e13_v13_missing_labels_data.zip`, 734 MB).

| Phần | Ca | Thành nhãn | Không phải | Để trống |
|---|---:|---:|---:|---:|
| Val (13 trang) | 280 | 227 | 27 | 26 |
| Train (172 trang) | 5.961 | 5.481 | 108 | 372 |
| Nhãn cũ nghi sai lớp | 958 | 945 đổi lớp | 13 giữ lớp | 0 |

179/201 trang đổi, thêm 5.708 object và 9.057 nét, **0 lệch** giữa `gt/*.json` và `.npz` (`changelog.json`). 707 object thêm chỉ mượn nét của object bên cạnh nên không có
nét riêng. User quyết 942 ca, agent 6.257 ca.

Dựng lại từ v12:

```powershell
py -3.12 research/dataset_history/e13_v13_missing_labels/build_e13_v13.py --auto
```

Bản tạm `datasets/e13_v13_val_verified` (`decisions_val.json`, `changelog_val.json`) chỉ có nhãn Val, đã được bản này thay.

- **Bản gốc (đóng băng, chỉ đọc):** `datasets/e13_v12_obj7_verified`.
- **Nguồn ca (`cases.json`, 6.241 ca):** object của E191 (`all_scores.npz`) không trùng nhãn nào (IoU < 0,5 với mọi nhãn và < 15 % diện tích
  nằm trên nhãn): Train 5.961 ca / 172 trang, Val 211 ca / 13 trang. Riêng Val thêm 69 ca chỉ os62 (E180) + hậu kỳ cũ tìm ra, để nhãn Val mới
  không chỉ đến từ model đang được chấm.
- **Code không tự thêm nhãn.** Chỉ ca user chọn "Đúng" mới thành nhãn, với lớp user chọn. "Viền sai" và "Không phải" chỉ lưu vết.
- **Quyết định:** `decisions.json`, trang duyệt ghi ngay sau mỗi lần bấm.

Mở lại trang duyệt: `py -3.12 tools/review_missing_labels.py serve` hoặc bấm đúp `duyet_nhan.bat`.

Sau khi có v13, điểm Val của model cũ và mới phải chấm lại trên cùng bản nhãn mới; không so với số trên v12.

## Lớp điền sẵn (2026-12-23)

- `prefill` sửa lớp gợi ý của ca **chưa duyệt** theo luật user xác nhận (`tools/taper_class.py`); trường `was` giữ lớp model gọi. Ca đã duyệt không đổi.
- Mục `relabel` (tab "Nhãn cũ"): 957 nhãn có sẵn trái với luật. "Đổi lớp" thì build gán lớp mới, "Giữ lớp cũ" thì để nguyên, chưa duyệt cũng để nguyên.
- 6 ca đọc bằng mắt nằm ở `by_eye` trong `cases.json`.

```powershell
py -3.12 tools/review_missing_labels.py prefill
```

## Agent tự quyết ca rõ (user yêu cầu 2026-12-23)

- User: "chỉ các phần bạn nghi ngờ mới đưa tôi duyệt". `auto_decisions.json` là phần agent quyết, mỗi ca có `why`; `skip` là để trống, không thành nhãn.
- `review.json` là danh sách thẻ hỏi user: 7 ca đã duyệt nhưng mâu thuẫn, 6 nhóm cùng kiểu, 3 nhóm nhãn cũ, 134 thẻ agent không chắc.
- `decisions.json` chỉ chứa quyết định của user và luôn thắng khi build với `--auto`.
- Trang duyệt: `/` là danh sách thẻ, `/all` là mọi ca như trước.
- Sau khi user trả lời: 12 côn lệch cùng bề rộng với đầu hộp gió về Eccentric Reducer theo câu trả lời nhóm; 66 ca user không biết là gì ghi `skip`, không hỏi lại.
