FastAPI version, health, readiness, recognition, streaming, lookup, media and metrics. Owner: B.

Chạy local: đặt `SIGNORA_BUNDLE_DIR` (thư mục bundle) rồi `python -m services.api`; mặc định nghe
`127.0.0.1:8000`. Mọi biến `SIGNORA_*` nằm ở `settings.py`. Chạy đủ dịch vụ: xem `docs/ops/`.

| Đường dẫn | Ghi chú |
|---|---|
| `GET /healthz` | Tiến trình còn sống |
| `GET /readyz` | Bundle đã chạy thử suy luận, PostgreSQL có pgvector và đủ migration, danh mục tra cứu đã nạp; hỏng thì 503 |
| `GET /v1/version` | `VersionInfo` của bundle đang phục vụ |
| `POST /v1/recognize` | Một đoạn `KeypointSequence`, tối đa 900 frame / 2 MB |
| `WS /v1/stream` | Chuỗi có khoảng nghỉ; quy tắc phía server ở đầu `stream.py` |
| `POST /v1/lookup`, `GET /v1/media/{entry_id}` | Xem `docs/retrieval/`; chỉ bật khi có `SIGNORA_DATABASE_URL` |
| `GET /metrics` | Prometheus |

Bundle nạp một lần lúc khởi động và không đổi tới khi tiến trình dừng. Bundle hỏng thì API vẫn lên
để `/readyz` nêu lý do. Lỗi REST luôn có thân `ApiError`; log là JSON, không chứa keypoint, nhãn,
văn bản tra cứu hay câu lỗi của ngoại lệ.

Migration: `python -m services.api.migrate up | down [--to N] | status` (cần
`SIGNORA_DATABASE_URL`). Thêm migration bằng cặp `infra/migrations/NNNN_ten.up.sql` và `.down.sql`.
