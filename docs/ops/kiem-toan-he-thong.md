# Kiểm toàn hệ thống

Chạy ngày 24/12/2026 trên máy Windows 11, 32 GB RAM. Lần đầu mọi phần chạy cùng nhau: app đóng gói, API trong Docker, PostgreSQL + pgvector, tra cứu, MLflow, Prometheus, Grafana.

- **Mã:** image API và `Signora.exe` đều dựng từ `57ca314`.
- **Mô hình:** gói tổng hợp `synthetic-app-demo-0` và `-1` (8 nhãn giả). Mọi kết quả nhận diện ở đây chỉ chứng minh đường truyền, **không phải độ chính xác**.
- **Tra cứu:** danh mục thật 7.664 clip, 1.182 nhãn, 1.182 vector e5-small.

## Các ca đã chạy

| Ca | Kết quả |
|---|---|
| Dựng từ đầu theo README: migrate, nạp danh mục, `up --wait` | Đạt, `/readyz` 200. Chưa nạp danh mục thì `up --wait` lỗi như tài liệu ghi, nạp xong tự sẵn sàng sau 4 giây |
| MLflow: ghi run, artifact, registry, tải lại | Đạt |
| REST và WebSocket trong container | Đạt, 8/8 mẫu tổng hợp ra đúng nhãn |
| Clip: Range 206/416, HEAD, SHA-256 so với inventory | Đạt trên 12 clip ngẫu nhiên. ID lạ, vượt thư mục, clip không nhãn đều trả 404 |
| Gợi ý theo nghĩa | Đạt, câu đầu tiên 247 ms, sau đó khoảng 20 ms |
| Prometheus và Grafana | Đạt, cả 13 panel có dữ liệu khi đã có lưu lượng |
| Tự kiểm `Signora.exe` với API thật | Đạt cả 8 mục |
| `Signora.exe`, tab Một từ | Đạt: chọn video hình vẽ ở đường dẫn có dấu, MediaPipe thấy thân và hai tay, có kết quả sau khoảng 2 giây |
| `Signora.exe`, tab Tra cứu | Đạt: ba câu trong `docs/report/slide.md` và một câu khác, clip chuyển sang trạng thái đang phát |
| `Signora.exe`, tab Chuỗi ký hiệu | Chỉ kiểm màn hình khi camera tắt, vì tab này cần camera |
| Chuỗi, app chạy từ mã nguồn, keypoint tổng hợp thay camera | Đạt: 4 từ ra đúng 4 thẻ, xác nhận được câu |
| Chuỗi, app chạy từ mã nguồn, MediaPipe thật trên hình vẽ | Đạt: 3 động tác hạ tay giữa chừng ra 3 thẻ |
| Deploy, deploy bản hai, lui bản, lui lần nữa | Đạt, 29–35 giây mỗi lượt |
| Deploy gói có đặc trưng phiên bản cũ | Bị từ chối, tự lui sau 118 giây, mã thoát 1 |

## Ca lỗi

| Ca | App và API phản ứng |
|---|---|
| Dừng hoặc giết API giữa phiên | App báo trong 0,2 giây, giữ các thẻ đã có, khoá nút Bắt đầu; tự nối lại khoảng 6 giây sau lệnh bật API, phiên mới chạy tiếp |
| API treo | App báo sau 20 giây, **Gửi lại lượt vừa rồi** ra đúng kết quả. Mở phiên mới thì báo sau 3 giây |
| Đổi mô hình khi app đang mở | App không nhận kết quả của mô hình mới, kiểm lại phiên bản rồi cho làm lại |
| API khác phiên bản bộ trích | Nhận diện bị khoá và nêu lý do, tra cứu vẫn chạy. Sửa API xong phải bấm **Kiểm tra lại** |
| PostgreSQL chết khi API đang chạy | `/readyz` 503. Nhận diện, khớp từ điển, BM25 và clip vẫn chạy; gợi ý theo nghĩa tắt rồi tự trở lại |
| API lên khi chưa có PostgreSQL | Nhận diện chạy, tra cứu báo chưa sẵn sàng rồi tự nạp trong khoảng 20 giây sau khi có PostgreSQL |
| Thiếu model embedding | `/readyz` 200, từ điển và BM25 vẫn chạy, `/v1/lookup/status` nêu lý do |

## Chạy liên tục 10 phút

Ba client cùng lúc: `Signora.exe` và hai app chạy từ mã nguồn. Tổng cộng 70 lượt một từ và 70 chuỗi ba từ từ keypoint tổng hợp, 235 lượt thao tác trên `Signora.exe`. Không có lỗi hay thẻ sai.

| | Đầu | Cuối | Cao nhất |
|---|---|---|---|
| API (gói SVM và e5-small) | 617 MB | 632 MB | 737 MB |
| `Signora.exe`, bộ nhớ riêng | 432 MB | 554 MB | 597 MB |

`Signora.exe` dao động 533–597 MB từ phút thứ ba, không tăng dần. API dùng chưa tới 40% `mem_limit` 2 GB nên giữ nguyên giới hạn. Khi đang phát clip 4K, app có lúc chiếm khoảng 1,5 GB.

## Lỗi đã sửa

**Clip 4K làm app đứng tới 6 giây** (`57ca314`). Đổi một khung 3840×2160 tốn khoảng 30 ms trên luồng giao diện nên khung dồn hàng. Danh mục có 103 clip 4K, trong đó có clip của "cơm" và "bác sĩ". App giờ bỏ bớt khung: clip 4K phát khoảng 13 khung/giây, clip nhỏ hơn vẫn khoảng 30.

## Điều cần biết

- Khi tay giơ yên mà MediaPipe rung, các từ có thể dính thành một thẻ. Gặp trên hình vẽ: ba động tác nghỉ tay trước ngực chỉ ra một thẻ. Chưa biết người thật có bị không. Khi demo nên hạ tay giữa hai từ.
- Trong lượt chạy này, `deploy.log` chỉ ghi lệnh Compose hỏng, lý do thật mất theo container bị thay. Đã sửa sau đó: log của API được chép ra trước khi lui, đường dẫn ở `api_log`. Bản sửa mới kiểm bằng Docker giả.

## NOT VERIFIED

- Camera thật và người thật; tab Chuỗi ký hiệu trên `Signora.exe` với camera.
- Mô hình học từ dữ liệu thật: độ chính xác, ngưỡng, RAM khi gói là mạng PyTorch.
- Máy Windows sạch. Bản `.exe` chỉ chạy trên máy phát triển.
- Các lệnh `uv sync` trong README: lượt này dùng môi trường Python có sẵn.
- Ảnh minh hoạ đã duyệt: chưa có snapshot nào.
