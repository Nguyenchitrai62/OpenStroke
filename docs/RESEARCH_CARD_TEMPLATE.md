# OpenStroke<N>: <bản trước> + <cơ chế mới, một dòng>

Sổ cái: F<..> (lỗi của bản trước), F<..> (thiết kế + kỳ vọng), F<..> (kết quả). Giả thuyết: H<..> (E<..>).
Code: `<file>` (`<class / hàm mới>`), ... Test: `tests/test_os<N>.py`. Model: `model=openstroke<N>`.

Ký hiệu: định nghĩa một lần các tên tập / metric dùng trong thẻ (ví dụ GT5, VW8, POLY50, POLY75, FULL, OOD7), hoặc trỏ tới thẻ đã định nghĩa.

> **Quy tắc bắt buộc (chốt 2026-12-07, xem `AGENTS.md §0`):**
> 1. **Đúng 7 mục chuẩn OpenOBB (`OpenOBB/docs/OPENOBB24.md`)** — không đổi tên, không bỏ mục, không đảo thứ tự.
> 2. **Báo cáo đủ mọi nhóm dữ liệu:** độ chính xác nét (raw model) chấm trên Val/OOD; **độ chính xác object cuối sau hậu kì BẮT BUỘC tính và báo đủ trên toàn bộ Train (`188p`) + Val (`13p`) + OOD** (tách rõ từng nhóm, không bao giờ chỉ báo riêng Val13).
> 3. **Luôn có mục `## 7. Phụ lục: kiến trúc theo lớp`** gồm biểu đồ Mermaid `flowchart TB` 4 màu (`borrowed` / `own` / `newv` / `io`), bảng chi tiết phần mới (`Khối | Lớp | Ra | Tham số`) và bảng tổng hợp tham số (`Phần | Tham số | Tỉ lệ | Nguồn`) đo từ code thật.
> 4. **Đồng bộ GitHub + GitLab:** mọi bản phát hành đi qua `py -3.12 tools/push_all.py` (không `git push origin main` lẻ); thẻ phải sạch theo bộ kiểm `rebrand_text` + `LEAK` của `tools/push_all.py`.

## 1. Bằng chứng

Số đo thật của bản trước, mỗi dòng một phát hiện. Không ghi kỳ vọng hay oracle ở đây trừ khi ghi rõ là oracle.

| Đo | Số | Nguồn |
|---|---|---|
| <điều đo, trên tập nào> | <số> | F<..> |

## 2. Bài học → cơ chế → kỳ vọng → điều chứng minh sai

Một dòng cho mỗi thay đổi. Cơ chế ghi đủ để người khác viết lại được (đầu vào, lớp, khởi tạo). Nếu đổi nhiều thứ cùng lúc thì ghi đây là
thay đổi gộp và nêu ablation nào tách được từng phần.

| Bài học | Cơ chế v<N> | Kỳ vọng | Chứng minh sai |
|---|---|---|---|
| <từ mục 1> | <thay đổi> | <số, ghi trước khi train> | <ngưỡng bác bỏ> |

## 3. Chi tiết

- Khối mượn (nguồn, license) và khối tự viết.
- Tham số: tổng và phần thêm so với bản trước (đo trực tiếp từ `build(..., img_pretrained=False)`). Bắt đầu đúng bằng bản trước khi nạp checkpoint cũ (`test_..._starts_as_...`).
- Chi phí dự kiến (thời gian / VRAM); ghi là dự kiến cho tới khi có log.

Sơ đồ và bảng từng lớp: mục 7 (cuối file).

## 4. Chỉ số kỳ vọng (ghi TRƯỚC khi train)

Khởi tạo, số epoch, dữ liệu, split, protocol chấm. Ghi đủ cả raw (Val/OOD) lẫn object cuối sau hậu kì trên **Train (`188p`) + Val (`13p`) + OOD**.

| | Bản trước | Mốc khác | **Kỳ vọng v<N>** |
|---|---|---|---|
| <metric chính> | | | |

Đạt: <điều kiện>. Bác bỏ: <điều kiện>. Không nới tiêu chí sau khi có số.

## 5. Lệnh

```bash
openstroke train data=<dataset> model=<checkpoint hoặc openstroke<N>> <chỉ các cờ thí nghiệm> epochs=<..> scores=true name=<run>
```

Lệnh chỉ gồm `data model epochs project name` và đúng cờ thí nghiệm. Ghi điều cần thấy trong log để biết lệnh chạy đúng.
Luôn thêm `scores=true` để chấm `best.pt` trên toàn bộ trang (`split=all`, `TTA ×1` → `<fold>/all_scores.npz`) ngay trong lệnh train; **không** viết cell `openstroke scores` riêng (lệnh đó chỉ để chấm lại một checkpoint khác).

## 6. Kết quả thật

Chỉ lấy từ log train và các bản chấm chính thức. Chưa có log thì ghi "chưa chạy". Với kết quả object sau hậu kì, luôn báo đủ **Train (`188p`) + Val (`13p`) + OOD** tách rõ từng nhóm.

| | Kỳ vọng | Kết quả |
|---|---|---|
| <metric> | <từ mục 4> | <số>, đạt / không đạt |

Kết luận từng giả thuyết theo đúng tiêu chí ghi trước, kể cả khi chạm tiêu chí bác bỏ. Điểm yếu còn lại và hướng bản sau.

## 7. Phụ lục: kiến trúc theo lớp

Bắt buộc có đủ 3 phần con dưới đây cho mọi thẻ `OPENSTROKE<N>.md` (ngay cả bản chỉ đổi dữ liệu / loss cũng vẽ luồng dữ liệu làm nổi bật phần đổi mới bằng màu cam `newv`, bảng phần mới `0` tham số và bảng tổng hợp tham số).

### Luồng dữ liệu

Xanh dương: mượn (pretrained ImageNet, BSD-3-Clause). Xanh lá: tự viết (kế thừa từ bản trước). Cam: mới ở v<N>. Nét đứt: tín hiệu phụ / không truyền gradient.

```mermaid
flowchart TB
  IN[/"Đầu vào vector<br/>N × (47 đặc trưng + 16 điểm) + đồ thị"/]
  RN["ResNet18 (ImageNet)<br/>/4 /8 /16 /32"]
  BASE["Thân kế thừa<br/>PTv3 U-Net + GAT + ..."]
  NEW["Khối / cơ chế mới ở v<N>"]
  OUT[/"Logit nét + đầu cạnh / cụm"/]

  IN --> RN & BASE
  RN --> BASE --> NEW --> OUT

  classDef borrowed fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef own fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef newv fill:#ffedd5,stroke:#ea580c,color:#0f172a
  classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
  class RN borrowed
  class BASE own
  class NEW newv
  class IN,OUT io
```

### Phần mới: <tên phần mới>, <số tham số>

| Khối | Lớp | Ra | Tham số |
|---|---|---|---|
| `<khối>` | `<mô tả lớp chính xác theo code>` | `<shape>` | `<số tham số>` |

### Tổng hợp

| Phần | Tham số | Tỉ lệ | Nguồn |
|---|---|---|---|
| Nhánh ảnh ResNet18 | `11,17M` | `~63,5 %` | mượn (ImageNet, BSD-3-Clause) |
| Phần tự viết kế thừa | `<X>M` | `<Y> %` | tự viết (`openstroke<prev>`) |
| **Phần mới v<N>** | **`<Z>`** | **`<W> %`** | tự viết |
| **Tổng** | **`<Tổng>`** | | `<T> %` tự viết |
