# Việc chưa xong và hướng phát triển

Trạng thái ngày 25/12/2026, mô hình và số đo lấy từ `4eaec73`. "Có mã" nghĩa là đã viết và có test tự động, chưa có nghĩa là đã nghiệm thu với dữ liệu hoặc người thật.

## 1. Đang chờ người

Các việc này không công cụ nào làm thay được. Hai việc đầu ảnh hưởng tới nhiều phần khác nhất.

| Việc | Thẻ | Ai | Chặn việc gì |
|---|---|---|---|
| Kiểm quyền phát clip trong demo và căn cứ gửi khung hình | SN-003 | Dương | Đóng thẻ cổng dữ liệu, ảnh minh hoạ |
| Hỏi giảng viên về hạn nộp, rubric, quy định AI | SN-002 | Dương hoặc An | Phạm vi và hình thức nộp |
| Quay và gán mốc video có khoảng nghỉ | SN-029 | An, Dương | Kiểm độc lập phần tách từ; kết quả đã khoá mà không có phần này |
| Duyệt đáp án của 110 truy vấn | SN-021 | An | Công bố số đo tra cứu |
| Tìm căn cứ cho phép gửi khung hình tới dịch vụ sinh ảnh | SN-032 | An | Sinh và duyệt ảnh minh hoạ (SN-034) |
| Thử `.exe` trên máy Windows sạch, với camera và người thật | SN-030 | Dương | Nghiệm thu bản phát hành |
| Đọc và giải thích được mã | SN-037 | An, Dương | Khai báo AI trong báo cáo |

## 2. Trạng thái từng phần

| Phần | Thẻ | Trạng thái | Bằng chứng |
|---|---|---|---|
| Môi trường, khung repo, CI | SN-001, 004 | Xong. CI xanh ở `4eaec73` | GitHub Actions run 51740451075 |
| Audit dữ liệu | SN-003 | Đã xem tay, cổng huấn luyện đã mở. Còn chờ kiểm quyền phát | `docs/data/viesign-audit.md` |
| Manifest, chống rò rỉ, DVC | SN-005 | Có mã. Đã thử khôi phục cache từ kho DVC trên cùng máy | `docs/data/manifests.md` |
| Trích điểm hàng loạt | SN-006, 008, 009 | Trích đủ 7.604 clip, không lỗi, đã kiểm toàn bộ. Chưa xem tay trái/phải với camera thật | `docs/data/keypoint-cache.md` |
| Hợp đồng dữ liệu | SN-007 | Có mã | `src/signora/contracts` |
| Bốn mô hình, chọn ngưỡng, khoá, chấm test | SN-011, 012, 017, 018, 019 | Xong 21/21 run trên dữ liệu thật, đã khoá | `docs/models/recognition.md` |
| Kết quả test cuối | SN-036 | Đã chấm một lần, 25/12/2026 | `D:/signora-derived/runs/test/tables.md` |
| Tách từ, chuỗi tổng hợp | SN-020 | Ngưỡng đã khoá, F1 ranh giới 0,838 trên chuỗi tổng hợp. Chưa kiểm trên video quay liền mạch | `docs/data/segmentation.md` |
| API nhận diện, WebSocket | SN-013, 023 | Chạy đạt trong Docker với mô hình thật | `docs/ops/kiem-toan-he-thong.md` |
| App: một từ, chuỗi, tra cứu | SN-014, 022, 024 | Chạy đạt với API thật, mô hình tổng hợp. Chuỗi trên `.exe` chưa thử với camera | `docs/ops/kiem-toan-he-thong.md`, `docs/desktop/` |
| Đóng gói `.exe` | SN-010, 025 | Tự kiểm đạt trên máy phát triển, cả với API thật. Workflow đóng gói đạt | `docs/ops/kiem-toan-he-thong.md`, run 51427664725 |
| Tra cứu, vector | SN-021 | Có mã và báo cáo đo. An chưa duyệt đáp án của bộ truy vấn | `docs/retrieval/danh-gia-tra-cuu.md` |
| Compose, MLflow | SN-015 | Dựng từ đầu theo hướng dẫn, chạy đạt | `docs/ops/chay-local.md` |
| Release, rollback | SN-026 | Triển khai được mô hình thật; lui bản mới thử với mô hình tổng hợp. Runner chưa bật | `docs/ops/cd-rollback.md` |
| Giám sát, CI mở rộng | SN-027 | 13 biểu đồ có dữ liệu khi chạy thử, chưa có số liệu phiên thật | `docs/ops/kiem-toan-he-thong.md` |
| Quy trình ảnh minh hoạ | SN-031, 032, 033, 035 | Có mã, **chưa có ảnh nào** | `docs/illustrations/README.md` |
| Mô hình thật chạy trong app | SN-016 | `.exe` chạy thông từ tệp video với API và mô hình thật. **Chưa thử với camera và người thật** | `docs/models/model-card.md` |
| Đo độ trễ | SN-028 | Đã đo chính thức 100 lượt mỗi đường: chuỗi p50 573 ms, một từ p50 27 ms. Nguồn là video, chưa đo với webcam | `docs/ops/do-tre.md` |
| Tích hợp cuối, video dự phòng | SN-038 | Có danh sách kiểm. **Chưa chạy trên SHA phát hành, chưa quay video** | `docs/ops/cong-cuoi.md` |

## 3. Thứ tự đến ngày bảo vệ

Theo lịch bảo vệ 09/01/2027. Ngày 25/12/2026 trong Action Plan không phải hạn cứng (An xác nhận 24/12/2026).

Đã xong: ký cổng huấn luyện, huấn luyện, khoá, chấm test, đưa mô hình thật vào API.

1. Thử `.exe` với camera, người thật và máy Windows sạch.
2. Hai thành viên đọc mã, điền các ô còn trống trong báo cáo và slide.
3. Đóng băng tính năng 20:00 ngày 04/01, kiểm toàn bộ ngày 05/01.
4. Quay video dự phòng ngày 06/01, tập dượt ngày 07–08/01.

**Nếu thiếu thời gian**, cắt theo thứ tự: ảnh minh hoạ, CD tự động. Không cắt việc thử với người thật và quay video dự phòng.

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
