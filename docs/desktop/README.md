# App desktop: chạy, đóng gói, kiểm

## Chạy từ mã nguồn

```powershell
uv sync --no-default-groups --group app
$env:SIGNORA_MODEL = "D:\models\holistic_landmarker.task"
uv run --no-sync python -m apps.desktop
```

API mặc định là `http://127.0.0.1:8000`; đổi bằng `--api` hoặc `SIGNORA_API_URL`. Mở app trước API cũng được, app tự nối lại mỗi 5 giây. Camera khác camera đầu tiên: đặt `SIGNORA_CAMERA=1`.

Phím tắt: F5 bắt đầu/kết thúc lượt, Esc huỷ, Enter tra cứu (Shift+Enter xuống dòng).

## Đóng gói

```powershell
uv sync --no-default-groups --group app --group build
powershell -File scripts/build_exe.ps1 -Python .venv\Scripts\python.exe -Model D:\models\holistic_landmarker.task
```

Script kiểm SHA-256 của model, tạo `dist/Signora/` (phát hành cả thư mục), quét tệp cấm (trọng số, video, dữ liệu, secret), ghi `SHA256SUMS`, rồi chạy `Signora.exe --smoke` từ một thư mục có dấu với `PATH` chỉ còn Windows và không có biến `PYTHON*`. Kết quả nằm ở `dist/smoke-report.json`. Tự kiểm đạt thì script nén cả thư mục thành `dist/Signora-<12 ký tự đầu của SHA>.zip` kèm `.zip.sha256`, là client để ghim vào release (`docs/ops/cd-rollback.md`). Còn thay đổi chưa commit thì tên và `build-info.json` có hậu tố `-dirty`, release không nhận. Đặt `SIGNORA_API_URL` trước khi chạy script thì tự kiểm gọi cả REST và WebSocket của API đó.

Kiểm trên máy Windows không có công cụ lập trình: [kịch bản từng bước](../ops/kiem-may-sach.md).

## Khi có sự cố

| Hiện tượng | Xử lý |
|---|---|
| "Windows đang chặn camera" | Bấm **Mở cài đặt camera**, bật cả quyền camera và quyền cho ứng dụng trên máy tính |
| "Chưa có API" | Chạy Docker Compose; app tự nối lại |
| "API không tương thích" | App và bundle khác `extractor_version` hoặc phiên bản client: dùng đúng cặp trong release manifest |
| App đóng đột ngột | Xem `%LOCALAPPDATA%\Signora\loi.log` (chỉ có vết lỗi, không có nội dung phiên) |

## Ảnh màn hình

Chụp từ app thật với API giả và hình que tổng hợp, không có người thật:
`python -m tests.desktop.make_screenshots`.

| | |
|---|---|
| ![Một từ, có kết quả](mot-tu-ket-qua.png) | ![Một từ, chưa chắc](mot-tu-chua-chac.png) |
| ![Chuỗi ký hiệu đang nhận](chuoi-dang-nhan.png) | ![Chuỗi, làm lại một thẻ](chuoi-xac-nhan.png) |
| ![Tra cứu, phát clip](tra-cuu-clip.png) | ![Tra cứu, xác nhận gợi ý](tra-cuu-xac-nhan-goi-y.png) |
| ![Minh hoạ từng bước](tra-cuu-minh-hoa.png) | ![Camera bị chặn, API lệch phiên bản](loi-camera-va-phien-ban.png) |
