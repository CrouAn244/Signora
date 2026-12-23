# Thẻ mô hình (model card)

Cập nhật 24/12/2026. **Chưa có mô hình nào học từ dữ liệu thật.** Mã huấn luyện và chấm điểm đã chạy trọn đường trên dữ liệu tổng hợp. Mọi ô kết quả ghi **NOT VERIFIED** cho tới khi cổng dữ liệu SN-003 mở và chạy xong. Chi tiết kỹ thuật: [recognition.md](recognition.md).

## 1. Mô hình làm gì

- Đầu vào: chuỗi toạ độ 67 điểm mốc của **một** ký hiệu, dài từ 0,25 đến 20 giây.
- Đầu ra: nhãn tiếng Việt kèm ba ứng viên, hoặc "chưa chắc", hoặc "đầu vào không hợp lệ".
- Từ vựng đóng: mô hình chỉ biết các từ trong danh sách của gói. Từ khác phải bị từ chối, nhưng việc từ chối cũng có thể sai.

Mô hình không hiểu câu, ngữ pháp, biểu cảm khuôn mặt hay khẩu hình. Các mô hình chính không dùng điểm mặt, nên những ký hiệu chỉ khác nhau ở nét mặt sẽ không phân biệt được.

## 2. Hai vai trò tách biệt

| | `evaluation` | `app_demo` |
|---|---|---|
| Mục đích | So sánh bốn phương pháp | Chạy trong ứng dụng |
| Từ vựng | 94 lớp và 447 lớp của SI447 | 94 lớp + 10 từ bổ sung |
| Dữ liệu học | Chỉ SI447-train | SI447-train + clip bổ sung của người thuộc train/val |
| Kiến trúc | SVM, GRU, TCN, ST-GCN nhỏ | Kiến trúc có macro-F1 validation trung bình cao nhất trên tập 94 lớp |

Trọng số, ngưỡng và bảng kết quả của hai vai trò không trộn. Mọi clip của người thuộc SI447-test bị chặn khỏi việc học ở cả hai vai trò (`ml/data/guards.py`).

## 3. Bốn phương pháp

| Phương pháp | Cấu hình (`configs/experiment.json`, `exp-2`) | Cách chọn |
|---|---|---|
| SVM RBF | 1.029 đặc trưng, PCA tối đa 128 chiều | Lưới 20 cặp C, gamma; chọn theo macro-F1 validation |
| GRU | hai chiều, 1 lớp, 128 đơn vị | Cấu hình cố định, seed 0, 1, 2 |
| TCN | 5 khối tích chập giãn, 128 kênh | Cấu hình cố định, seed 0, 1, 2 |
| ST-GCN nhỏ | 6 khối, 48 rồi 96 kênh | Cấu hình cố định, seed 0, 1, 2 |

Ba mạng dùng chung ngân sách: tối đa 200 epoch, dừng sớm sau 40 epoch không cải thiện, lô 64, AdamW. Tăng cường dữ liệu chỉ áp dụng cho train và không lật ngang, vì lật sẽ đổi tay trái thành tay phải.

## 4. Từ chối

- Mạng dùng xác suất softmax lớn nhất, SVM dùng khoảng cách điểm giữa lớp nhất và lớp nhì. **Điểm chưa được hiệu chuẩn, không phải xác suất đúng.**
- Ngưỡng chọn trên validation và các từ ngoài từ vựng của validation, không dùng test.
- `app-demo` có tập dev nhỏ (88 clip, 39 lớp) và không có clip dev nào cho mười từ bổ sung. Nếu phần dev dùng để chọn ngưỡng dưới 20 clip, ngưỡng được kế thừa và ghi là `heuristic`. Dù chọn được trên dev, ngưỡng không nói gì về riêng mười từ bổ sung.

## 5. Kết quả

Điền từ `D:/signora-derived/runs/test/tables.md` và `results.json` do `python -m ml.eval.score_test` sinh. Không chép tay số từ nơi khác.

### 94 lớp (253 clip test, 6 người)

| Phương pháp | Seed | Macro-F1 | Top-1 | AUROC | FAR | Coverage |
|---|---|---|---|---|---|---|
| SVM RBF | tất định | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED |
| GRU | 0, 1, 2 | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED |
| TCN | 0, 1, 2 | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED |
| ST-GCN nhỏ | 0, 1, 2 | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED |

### 447 lớp (887 clip test, 12 người)

| Phương pháp | Seed | Macro-F1 | Top-1 | AUROC | FAR | Coverage |
|---|---|---|---|---|---|---|
| SVM RBF | tất định | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED |
| GRU | 0, 1, 2 | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED |
| TCN | 0, 1, 2 | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED |
| ST-GCN nhỏ | 0, 1, 2 | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED |

### app-demo (270 clip test, 6 người)

| Nhóm | Lớp có test | Macro-F1 | Top-1 | Lớp không có test |
|---|---|---|---|---|
| Lõi SI447 | 94/94 | NOT VERIFIED | NOT VERIFIED | không |
| Bổ sung | 7/10 | NOT VERIFIED | NOT VERIFIED | bạn, muốn, ai |

## 6. Đóng gói và truy vết

Mỗi mô hình là một thư mục gồm `bundle.json`, một tệp trọng số (`svm.npz` hoặc `weights.pt`) và `provenance.json` (lệnh tái lập). `bundle.json` ghi vai trò, danh sách nhãn, ngưỡng và nguồn ngưỡng, cấu hình phân đoạn, seed, SHA mã nguồn, hash manifest huấn luyện, phiên bản bộ trích điểm và SHA-256 của tệp trọng số. API từ chối gói có hash, vai trò hoặc bộ trích điểm không khớp. Gói không dùng pickle.

MLflow có ba registry riêng: `signora-eval-subset`, `signora-eval-447`, `signora-app-demo`.

## 7. Giới hạn và rủi ro

- Không có người biết ngôn ngữ ký hiệu kiểm chứng nhãn và kết quả.
- Mỗi lớp ít mẫu, tập test ít người. Chênh lệch nhỏ giữa hai phương pháp có thể chỉ là ngẫu nhiên.
- Từ "nhà" học từ một người; "bạn", "muốn", "ai" không có clip test.
- Video huấn luyện khác webcam về góc quay, ánh sáng và khung hình. Mức giảm khi dùng webcam: **NOT VERIFIED**.
- Người dùng phải xem lại và xác nhận kết quả. Không dùng trong tình huống y tế, pháp lý, khẩn cấp hoặc thay người phiên dịch.
