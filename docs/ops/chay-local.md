# Chạy dịch vụ local bằng Docker Compose

Mọi cổng chỉ mở ở `127.0.0.1`. Tổng `mem_limit` 4,4 GB; các dịch vụ không tự bật lại cùng Docker Desktop. API với gói SVM và e5-small dùng khoảng 630 MB, cao nhất đo được 737 MB.

Kết quả chạy thử toàn hệ thống: [kiem-toan-he-thong.md](kiem-toan-he-thong.md).

| Dịch vụ | Địa chỉ | Ghi chú |
|---|---|---|
| API | http://127.0.0.1:8000 | `/readyz`, `/v1/version`, `/metrics` |
| PostgreSQL + pgvector | 127.0.0.1:5433 | DB `signora`; role `postgres` cho migration và nạp danh mục, `signora_api` chỉ đọc |
| MLflow | http://127.0.0.1:5001 | tracking, registry, artifact qua server |
| Prometheus | http://127.0.0.1:9090 | giữ 30 ngày hoặc 1 GB |
| Grafana | http://127.0.0.1:3001 | tài khoản `admin`, dashboard "Signora API" mở sẵn |

## Lần đầu

1. Chép `infra/.env.example` thành `infra/.env`, điền bốn mật khẩu (chỉ chữ và số) và bốn thư mục mount. Git bỏ qua `infra/.env`.
2. Chạy từ gốc repo:

```sh
docker compose --env-file infra/.env -f infra/compose.yaml up -d --wait postgres mlflow   # đủ cho train
docker compose --env-file infra/.env -f infra/compose.yaml build api                      # nặng, một lần
docker compose --env-file infra/.env -f infra/compose.yaml run --rm migrate
# nạp danh mục tra cứu một lần: xem docs/retrieval/README.md
docker compose --env-file infra/.env -f infra/compose.yaml up -d --wait                   # tất cả
```

Compose cần đủ bốn biến thư mục ngay từ lệnh đầu; chưa có gì để mount thì trỏ tạm vào một thư mục rỗng. Chưa nạp danh mục thì `/readyz` báo `lookup` chưa sẵn sàng và `up --wait` lỗi.

Migration chạy tự động trước API (dịch vụ `migrate`). Chạy tay từ host:
`SIGNORA_DATABASE_URL=postgresql://postgres:<mật khẩu>@127.0.0.1:5433/signora python -m services.api.migrate up`.

## Kiểm

```sh
python scripts/smoke_mlflow.py
docker compose --env-file infra/.env -f infra/compose.yaml exec api \
  python -m services.api.smoke --bundle-version <phiên bản> --role app_demo --extractor <extractor>
```

Train ghi vào MLflow bằng `MLFLOW_TRACKING_URI=http://127.0.0.1:5001`.

## Dừng

`docker compose --env-file infra/.env -f infra/compose.yaml down` giữ nguyên volume. Thêm `-v` là **xoá hết** dữ liệu Postgres, MLflow, Prometheus và Grafana.

Mật khẩu chỉ được đọc khi volume Postgres còn trống; đổi `infra/.env` về sau phải đổi cả role trong DB.

## Hỏng thì xem gì

- API không lên: `docker compose ... logs api`. Bundle hỏng thì dòng `bundle_load_failed` có trường `reason`, `/readyz` trả 503. Gói tạo trước khi phiên bản đặc trưng đổi sẽ bị từ chối: tạo lại gói bằng mã hiện tại.
- `/readyz` báo `lookup`: chưa nạp danh mục. Riêng phần gợi ý ngữ nghĩa thiếu model thì vẫn sẵn sàng, xem `GET /v1/lookup/status`.
- `/readyz` báo migration thiếu hoặc lệch: chạy lại dịch vụ `migrate`.
- Log là JSON, không có keypoint, nhãn hay văn bản tra cứu.

## Giám sát

Prometheus đọc `/metrics` mỗi 5 giây. Dashboard "Signora API" có: trạng thái sẵn sàng, bundle và vai trò, độ trễ từng khâu, thời gian chờ chốt đoạn, số đoạn theo trạng thái (gồm uncertain), lỗi theo mã, frame thiếu, backlog. Nhãn chỉ nhận giá trị cố định (route, trạng thái, mã lỗi, khâu), không có mã phiên hay nội dung.

Tỷ lệ uncertain tăng chỉ là dấu hiệu để kiểm tra (camera, ánh sáng, từ ngoài vốn), chưa chứng minh dữ liệu đã lệch so với lúc train.
