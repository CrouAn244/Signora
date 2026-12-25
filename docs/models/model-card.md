# Thẻ mô hình (model card)

Cập nhật 25/12/2026. 21 mô hình học từ dữ liệu thật, khoá ở freeze `bf3768a0d812`, mã `4eaec73`, rồi chấm test một lần. Chi tiết kỹ thuật: [recognition.md](recognition.md).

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
- `app-demo` có tập dev nhỏ (88 clip, 39 lớp) và không có clip dev nào cho mười từ bổ sung. Ngưỡng hiện tại (0,483) chọn trên 40 clip của 5 người không tham gia lần học cuối và 80 clip ngoài từ vựng. Ngưỡng không nói gì về riêng mười từ bổ sung.
- Kết quả từ chối của app trên test (270 clip trong từ vựng, 426 clip ngoài): AUROC 0,684, FAR 0,188, coverage 0,467, đúng 0,905 trong phần được nhận.
- Từ chối của SVM không dùng được: khoảng cách hai lớp đầu của SVM một-đối-một gần như luôn bằng một phiếu, AUROC khoảng 0,5.

## 5. Kết quả

Nguồn: `D:/signora-derived/runs/test/tables.md` và `results.json` do `python -m ml.eval.score_test` sinh. Mạng ghi trung bình ± độ lệch chuẩn qua ba seed.

### 94 lớp (253 clip test, 6 người)

| Phương pháp | Seed | Macro-F1 | Top-1 | AUROC | FAR | Coverage |
|---|---|---|---|---|---|---|
| SVM RBF | tất định | 0,339 | 0,407 | 0,482 | 0,000 | 0,000 |
| GRU | 0, 1, 2 | 0,530 ± 0,019 | 0,568 ± 0,020 | 0,697 ± 0,006 | 0,213 ± 0,012 | 0,497 ± 0,016 |
| TCN | 0, 1, 2 | 0,636 ± 0,044 | 0,668 ± 0,027 | 0,711 ± 0,015 | 0,161 ± 0,109 | 0,453 ± 0,115 |
| ST-GCN nhỏ | 0, 1, 2 | 0,622 ± 0,020 | 0,650 ± 0,020 | 0,696 ± 0,006 | 0,152 ± 0,010 | 0,433 ± 0,057 |

### 447 lớp (887 clip test, 12 người)

| Phương pháp | Seed | Macro-F1 | Top-1 | AUROC | FAR | Coverage |
|---|---|---|---|---|---|---|
| SVM RBF | tất định | 0,169 | 0,232 | 0,521 | 0,000 | 0,003 |
| GRU | 0, 1, 2 | 0,276 ± 0,007 | 0,334 ± 0,003 | 0,595 ± 0,011 | 0,051 ± 0,026 | 0,152 ± 0,016 |
| TCN | 0, 1, 2 | 0,337 ± 0,008 | 0,389 ± 0,012 | 0,588 ± 0,007 | 0,074 ± 0,011 | 0,167 ± 0,017 |
| ST-GCN nhỏ | 0, 1, 2 | 0,310 ± 0,007 | 0,374 ± 0,001 | 0,600 ± 0,013 | 0,098 ± 0,012 | 0,220 ± 0,021 |

### app-demo (270 clip test, 6 người)

| Nhóm | Lớp có test | Macro-F1 | Top-1 | Lớp không có test |
|---|---|---|---|---|
| Lõi SI447 | 94/94 | 0,608 | 0,648 | không |
| Bổ sung | 7/10 | 0,560 | 0,588 | bạn, muốn, ai |

## 6. Đóng gói và truy vết

Mỗi mô hình là một thư mục gồm `bundle.json`, một tệp trọng số (`svm.npz` hoặc `weights.pt`) và `provenance.json` (lệnh tái lập). `bundle.json` ghi vai trò, danh sách nhãn, ngưỡng và nguồn ngưỡng, cấu hình phân đoạn, seed, SHA mã nguồn, hash manifest huấn luyện, phiên bản bộ trích điểm và SHA-256 của tệp trọng số. API từ chối gói có hash, vai trò hoặc bộ trích điểm không khớp. Gói không dùng pickle.

MLflow có ba registry riêng: `signora-eval-subset`, `signora-eval-447`, `signora-app-demo`.

## 7. Giới hạn và rủi ro

- Không có người biết ngôn ngữ ký hiệu kiểm chứng nhãn và kết quả.
- Kết quả chênh nhiều giữa từng người test: Top-1 của TCN trên 94 lớp từ 0,361 (12 clip) đến 0,808 (66 clip).
- Mỗi lớp ít mẫu, tập test ít người. Chênh lệch nhỏ giữa hai phương pháp có thể chỉ là ngẫu nhiên.
- Từ "nhà" học từ một người; "bạn", "muốn", "ai" không có clip test.
- Video huấn luyện khác webcam về góc quay, ánh sáng và khung hình. Mức giảm khi dùng webcam: **NOT VERIFIED**.
- Người dùng phải xem lại và xác nhận kết quả. Không dùng trong tình huống y tế, pháp lý, khẩn cấp hoặc thay người phiên dịch.
