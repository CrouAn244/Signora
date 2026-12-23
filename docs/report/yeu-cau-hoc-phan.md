# Đối chiếu yêu cầu học phần

Trạng thái ngày 24/12/2026 (SN-002).

## 1. Hai việc cần làm ngay

1. **Chưa có ngày nộp chính thức bằng văn bản.** Action Plan đã nộp ghi hạn hoàn thành 25/12/2026. An xác nhận ngày 24/12/2026 rằng đây không phải hạn cứng. Nhóm làm theo lịch bảo vệ **09/01/2027**. Vẫn nên hỏi giảng viên ngày nộp hồ sơ.
2. **Chưa có rubric gốc.** Slide chương 1–4 không có thang điểm. Bảng dưới dựa trên ma trận nghiệm thu do nhóm tự viết trong Action Plan, mục 13.3. Đạt bảng này **chưa chắc** đạt yêu cầu của môn.

Hai yêu cầu CLO1, CLO2 được trích lại từ tài liệu "Danh sách 20 đề tài". Tài liệu này không có trong hồ sơ của nhóm, nên nguyên văn là NOT VERIFIED.

## 2. Bảng đối chiếu

Quy ước trạng thái:

- **Đạt**: có bằng chứng đủ theo tiêu chí của Action Plan.
- **Một phần**: đã chạy được với dữ liệu tổng hợp hoặc còn thiếu bằng chứng thật.
- **Chưa**: chưa có bằng chứng.

| Yêu cầu | Thẻ | Bằng chứng hiện có | Trạng thái | Còn thiếu |
|---|---|---|---|---|
| CLO1: bốn phương pháp, cùng cách chia, hai bảng SI447, phân tích lỗi | SN-011, 012, 017, 018, 019, 036 | Mã bốn mô hình, `configs/experiment.json`, hash manifest, đo tốc độ trên dữ liệu tổng hợp | **Một phần** | Huấn luyện thật, hai bảng kết quả, phân tích lỗi. Chờ SN-003 |
| CLO2: ứng dụng, API, mô hình thật, tra cứu, phiên hoàn chỉnh | SN-013, 014, 021–024, 025, 016 | App ba màn hình, API, bản `.exe` tự kiểm đạt trên máy phát triển | **Một phần** | Mô hình thật, chạy với người thật, máy Windows sạch |
| MLOps, registry | SN-011, 012, 015 | Gói suy luận có hash, MLflow trong Compose, ba registry tách biệt | **Một phần** | Một run thật truy ngược được về dữ liệu |
| Cơ sở dữ liệu vector | SN-021, 022 | Bảng vector, truy vấn pgvector, 110 truy vấn thử, [báo cáo đo](../retrieval/danh-gia-tra-cuu.md) | **Một phần** | An duyệt đáp án mong đợi |
| CI/CD | SN-004, 026, 027 | CI xanh ở `afcf536`; workflow đóng gói `.exe` chạy đạt; nhật ký deploy và rollback với mô hình tổng hợp | **Một phần** | Bản phát hành với mô hình thật. CD tự động chưa bật |
| Giám sát | SN-027 | Prometheus, dashboard Grafana, nhãn metric không chứa nội dung | **Một phần** | Số liệu từ phiên chạy thật |
| Trung thực dữ liệu | SN-003, 005, 036, 037 | [Thẻ dữ liệu](../data/data-card.md), chốt chặn rò rỉ, nhãn "ít dữ liệu", bảng riêng cho app | **Một phần** | An xem tay, bảng kết quả cuối |
| Quy trình 10 bước (chương 3) | SN-037 | [Báo cáo](bao-cao.md) theo đủ mười mục | **Một phần** | Mục 8 chưa có số |
| Đạo đức AI (chương 3) | SN-037 | Báo cáo mục 11, đối chiếu mười nguyên tắc | **Một phần** | Hai thành viên đọc và xác nhận |
| Khai báo dùng AI | SN-037 | Báo cáo mục 13 | **Một phần** | Quy định của môn, bảng xác nhận đọc hiểu mã |
| Báo cáo, slide, demo | SN-037, 038 | Bản nháp báo cáo, [dàn ý slide và kịch bản](slide.md) | **Một phần** | Mẫu nộp, số liệu, video dự phòng, tập dượt |

Chưa có mục nào được ghi **Đạt**.

## 3. Hồ sơ bàn giao theo Action Plan, mục 14.1

| Hạng mục | Vị trí | Trạng thái |
|---|---|---|
| App `.exe` và hướng dẫn | `docs/desktop/README.md` | Có bản thử, chưa có bản phát hành |
| Mã nguồn không kèm dữ liệu, trọng số, mật khẩu | Repo, `.gitignore` | Có |
| Cấu hình triển khai, danh sách phiên bản tương thích | `infra/`, `releases/` | Có cấu hình, chưa có release |
| Mô tả dữ liệu, mô hình | `docs/data/data-card.md`, `docs/models/model-card.md` | Có, thiếu kết quả |
| Manifest được phép chia sẻ | `manifests/` | Có |
| Cách tái lập thí nghiệm | `README.md`, `docs/models/recognition.md` | Có |
| Hai bảng SI447, bảng app, phân tích lỗi | Báo cáo mục 8 | Chưa |
| Đo tách từ, WER tổng hợp, tra cứu, độ trễ | Báo cáo mục 8 | Chưa |
| Nhật ký CI/CD, rollback | `docs/ops/cd-rollback.md` | Có bản thử tổng hợp |
| Slide, kịch bản demo | [slide.md](slide.md) | Có dàn ý |
| Video dự phòng | | Chưa quay |

## 4. Câu hỏi cho giảng viên

Dương phụ trách SN-002; An hỏi thay cũng được. Ghi lại ngày, người trả lời và nguyên văn câu trả lời.

**Gấp, hỏi hôm nay**

1. Hạn nộp sản phẩm và báo cáo là ngày giờ nào? Ngày 25/12/2026 trong Action Plan có phải hạn cứng không, nếu buổi bảo vệ là 09/01/2027?
2. Thầy/cô có thể gửi rubric hoặc thang điểm chi tiết không? Điểm cá nhân và điểm nhóm được tách thế nào?

**Ảnh hưởng tới việc còn lại**

3. Môn quy định thế nào về dùng AI để viết mã và viết báo cáo? Cần khai báo theo mẫu nào? Phần lớn mã của nhóm do AI viết, nhóm kiểm thử và chịu trách nhiệm, như vậy có được chấp nhận không?
4. Triển khai tự động lên chính laptop của nhóm có đạt yêu cầu CI/CD không, hay phải có máy chủ hoặc máy đích riêng?
5. Triển khai bằng một lệnh, có nhật ký và tự lui bản, nhưng người chạy bằng tay, có được tính là CD không?
6. Những thành phần vận hành nào là bắt buộc: registry, giám sát, dashboard, cơ sở dữ liệu vector?
7. Yêu cầu số lượng mô hình được tính thế nào? Bốn mô hình nhận diện đã đủ chưa, mô hình embedding dùng để tra cứu có được tính không?
8. Có bắt buộc thử với người dùng thật không? Nhóm chưa có người biết ngôn ngữ ký hiệu tham gia.

**Hình thức nộp**

9. Báo cáo và slide có mẫu, định dạng (DOCX, PDF), số trang tối thiểu không? Có phải nộp lại Action Plan và WBS đã cập nhật không?
10. Thời lượng trình bày, demo và hỏi đáp là bao nhiêu? Có được dùng video quay sẵn khi demo trực tiếp hỏng không?
11. Video của VieSign chưa rõ quyền phân phối lại từng clip. Nhóm nộp mã, manifest và hướng dẫn tải, không nộp video và trọng số, có được không? Nếu cần nộp trọng số thì gửi bằng cách nào?
12. Đề tài nằm ngoài danh sách 20 đề tài. Thầy/cô có thể xác nhận lại bằng văn bản hoặc email để nhóm lưu hồ sơ không?
13. Thầy/cô có thể gửi lại nguyên văn yêu cầu CLO trong tài liệu "Danh sách 20 đề tài" không?

### Ghi câu trả lời

| Câu | Ngày | Người trả lời | Nội dung | Việc phải đổi |
|---|---|---|---|---|
| 1 | [CẦN ĐIỀN] | | | |
| 2 | [CẦN ĐIỀN] | | | |
| 3 | [CẦN ĐIỀN] | | | |

Thêm dòng cho các câu còn lại khi có trả lời.
