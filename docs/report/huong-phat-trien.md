# Việc chưa xong và hướng phát triển

Trạng thái ngày 24/12/2026, `develop` ở `afcf536`. "Có mã" nghĩa là đã viết và có test tự động, chưa có nghĩa là đã nghiệm thu với dữ liệu hoặc người thật.

## 1. Đang chờ người

Các việc này không công cụ nào làm thay được. Hai việc đầu chặn nhiều việc khác nhất.

| Việc | Thẻ | Ai | Chặn việc gì |
|---|---|---|---|
| Xem tay 32 cặp hình nghi cùng nguồn, 2 tệp chưa so đủ và mẫu clip, rồi ký cổng dữ liệu | SN-003 | An | Toàn bộ huấn luyện, chọn ngưỡng, kết quả, mô hình của app |
| Hỏi giảng viên về hạn nộp, rubric, quy định AI | SN-002 | Dương hoặc An | Phạm vi và hình thức nộp |
| Quay và gán mốc video có khoảng nghỉ | SN-029 | An, Dương | Kiểm độc lập phần tách từ |
| Duyệt đáp án của 110 truy vấn | SN-021 | An | Công bố số đo tra cứu |
| Tìm căn cứ cho phép gửi khung hình tới dịch vụ sinh ảnh | SN-032 | An | Sinh và duyệt ảnh minh hoạ (SN-034) |
| Thử `.exe` trên máy Windows sạch, với camera và người thật | SN-030 | Dương | Nghiệm thu bản phát hành |
| Đọc và giải thích được mã | SN-037 | An, Dương | Khai báo AI trong báo cáo |

## 2. Trạng thái từng phần

| Phần | Thẻ | Trạng thái | Bằng chứng |
|---|---|---|---|
| Môi trường, khung repo, CI | SN-001, 004 | Xong. CI xanh ở `afcf536` | GitHub Actions run 51432165784 |
| Audit dữ liệu | SN-003 | Phần máy xong, chờ xem tay | `docs/data/viesign-audit.md` |
| Manifest, chống rò rỉ, DVC | SN-005 | Có mã. Đã thử khôi phục cache từ kho DVC trên cùng máy | `docs/data/manifests.md` |
| Trích điểm hàng loạt | SN-006, 008, 009 | Trích đủ 7.604 clip, không lỗi, đã kiểm toàn bộ. Chưa xem tay trái/phải với camera thật | `docs/data/keypoint-cache.md` |
| Hợp đồng dữ liệu | SN-007 | Có mã | `src/signora/contracts` |
| Bốn mô hình, chọn ngưỡng, khoá, chấm test | SN-011, 012, 017, 018, 019 | Có mã, chạy trọn đường với dữ liệu tổng hợp | `docs/models/recognition.md` |
| Kết quả test cuối | SN-036 | **Chưa có** | sẽ ở `D:/signora-derived/runs/test/` |
| Tách từ, chuỗi tổng hợp | SN-020 | Có mã, ngưỡng chưa hiệu chuẩn | `docs/data/segmentation.md` |
| API nhận diện, WebSocket | SN-013, 023 | Chạy đạt trong Docker cùng app, mô hình tổng hợp | `docs/ops/kiem-toan-he-thong.md` |
| App: một từ, chuỗi, tra cứu | SN-014, 022, 024 | Chạy đạt với API thật, mô hình tổng hợp. Chuỗi trên `.exe` chưa thử với camera | `docs/ops/kiem-toan-he-thong.md`, `docs/desktop/` |
| Đóng gói `.exe` | SN-010, 025 | Tự kiểm đạt trên máy phát triển, cả với API thật. Workflow đóng gói đạt | `docs/ops/kiem-toan-he-thong.md`, run 51427664725 |
| Tra cứu, vector | SN-021 | Có mã và báo cáo đo. An chưa duyệt đáp án của bộ truy vấn | `docs/retrieval/danh-gia-tra-cuu.md` |
| Compose, MLflow | SN-015 | Dựng từ đầu theo hướng dẫn, chạy đạt | `docs/ops/chay-local.md` |
| Release, rollback | SN-026 | Chạy thử với mô hình tổng hợp. Runner chưa bật | `docs/ops/cd-rollback.md` |
| Giám sát, CI mở rộng | SN-027 | 13 biểu đồ có dữ liệu khi chạy thử, chưa có số liệu phiên thật | `docs/ops/kiem-toan-he-thong.md` |
| Quy trình ảnh minh hoạ | SN-031, 032, 033, 035 | Có mã, **chưa có ảnh nào** | `docs/illustrations/README.md` |
| Mô hình thật chạy trong app | SN-016 | **Chưa làm** | |
| Đo độ trễ | SN-028 | Có script, mới chạy thử với dữ liệu tổng hợp. **Chưa đo chính thức** | `docs/ops/do-tre.md` |
| Tích hợp cuối, video dự phòng | SN-038 | Có danh sách kiểm. **Chưa chạy với mô hình thật, chưa quay video** | `docs/ops/cong-cuoi.md` |

## 3. Thứ tự đến ngày bảo vệ

Theo lịch bảo vệ 09/01/2027. Ngày 25/12/2026 trong Action Plan không phải hạn cứng (An xác nhận 24/12/2026).

1. An xem tay và ký cổng dữ liệu.
2. Huấn luyện, chọn ngưỡng trên validation, khoá danh sách, chấm test một lần.
3. Đưa mô hình thật vào API và app, đo độ trễ.
4. Điền số vào báo cáo, thẻ mô hình và slide.
5. Đóng băng tính năng 20:00 ngày 04/01, kiểm toàn bộ ngày 05/01.
6. Quay video dự phòng ngày 06/01, tập dượt ngày 07–08/01.

**Nếu thiếu thời gian**, cắt theo thứ tự: ảnh minh hoạ, CD tự động, số seed từ ba xuống một (ghi rõ trong bảng). Không cắt việc xem tay, tách người test hoặc chấm test sau khi khoá.

## 4. Mở rộng sau môn học

| Hướng | Vì sao cần | Điều kiện |
|---|---|---|
| Kiểm chứng với cộng đồng người Điếc | Chưa biết sản phẩm có ích thật không | Người tham gia đồng ý và được bảo vệ dữ liệu |
| Dữ liệu có quyền rõ, thêm người, thêm từ giao tiếp | Đây là giới hạn lớn nhất của mô hình | Quy trình xin phép; VSL400 được duyệt |
| Dùng thêm điểm mặt | Nét mặt mang nghĩa trong ngôn ngữ ký hiệu | Thí nghiệm so sánh có và không có mặt (SN-041) |
| So nhiều mô hình embedding | Chọn mô hình tra cứu có căn cứ | SN-040 |
| Mở rộng ảnh minh hoạ | Dễ học hơn video | Có quyền và người duyệt (SN-042) |
| Câu ký hiệu liên tục | Gần giao tiếp thật hơn | Dữ liệu câu và cách đánh giá mới. Không suy ra được từ việc thêm từ đơn |
| Máy chủ riêng, web, di động, đọc thành tiếng | Dễ dùng hơn | Sau khi nhận diện đủ tin cậy; xem lại quyền riêng tư khi dữ liệu rời máy |

Thêm từ vựng chỉ có ý nghĩa khi có thêm người và mẫu kiểm thử.
