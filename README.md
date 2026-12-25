# Signora

Nguyên mẫu hỗ trợ giao tiếp giữa ngôn ngữ ký hiệu Việt Nam và văn bản tiếng Việt, đồ án học phần Phát triển các hệ thống thông minh.

- **Ký hiệu → chữ:** ra dấu trước camera, app Windows trích điểm mốc trên máy và gửi toạ độ tới API cục bộ để nhận diện. Hỗ trợ một từ, hoặc nhiều từ có nghỉ tay giữa các từ.
- **Chữ → ký hiệu:** nhập văn bản, app tìm ký hiệu cho từng từ và tô rõ phần chưa có.

Hệ thống không dịch câu và không thay người phiên dịch. Nhóm chưa có người biết ngôn ngữ ký hiệu kiểm chứng.

> **Trạng thái 25/12/2026:** đã huấn luyện và chấm test trên dữ liệu thật; mô hình 104 từ của app chạy được trong API cục bộ. Checkpoint không nằm trong repo, nên bản sao mới vẫn dùng mô hình tổng hợp để thử hệ thống ở mục 4 và 5. Chưa thử với người thật trước camera. Chi tiết: [việc chưa xong](docs/report/huong-phat-trien.md).

## 1. Cần có

- Windows 11 x64. Phát triển và chạy API cũng được trên Linux x64.
- [uv](https://docs.astral.sh/uv/) **0.13.6**, Git, Docker Desktop (WSL2).
- Huấn luyện mạng: GPU NVIDIA dùng được CUDA 12.8.

Mọi lệnh chạy từ gốc repo. Lệnh nhiều dòng dùng PowerShell.

## 2. Cài đặt và kiểm

```powershell
uv python install 3.12.16
uv lock --check
uv sync --locked --no-default-groups --group dev
uv run --no-sync python scripts/smoke_profile.py --profile dev
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy
uv run --no-sync pytest -q
```

Git phải có trong `PATH` vì test kiểm chính sách ignore. Test cần PySide6, torch hoặc PostgreSQL tự bỏ qua khi môi trường không có.

Mỗi nhóm phụ thuộc dùng cho một việc. `uv sync` thay toàn bộ môi trường hiện tại; muốn giữ nhiều nhóm cùng lúc thì đặt `UV_PROJECT_ENVIRONMENT` sang thư mục khác trước khi sync.

| Việc | Lệnh sync | Tự kiểm |
|---|---|---|
| App và trích điểm mốc (Windows) | `uv sync --locked --no-default-groups --group app` | `--profile win-app` |
| Huấn luyện (Windows, GPU) | `uv sync --locked --no-default-groups --group ml` | `--profile win-ml` |
| API (Linux, CPU) | `uv sync --locked --no-default-groups --group api` | `--profile linux-api` |
| Đóng gói `.exe` | `uv sync --locked --no-default-groups --group app --group build` | `scripts/build_exe.ps1` |

Các lệnh `python -m ml...`, `python -m scripts...` và `python -m apps...` cần thêm:

```powershell
$env:PYTHONPATH = "src;."; $env:PYTHONUTF8 = "1"
```

**Đường dẫn có dấu tiếng Việt:** MediaPipe dừng cứng khi thư mục làm việc có dấu và model được nạp bằng đường dẫn. Mã của Signora nạp model bằng bộ đệm nên tránh được lỗi này. Script tự viết với MediaPipe thì chạy từ thư mục không dấu.

## 3. Dữ liệu và mô hình trích điểm

Dữ liệu, video, điểm mốc, trọng số không nằm trong repo.

1. **Model MediaPipe:** tải [holistic_landmarker.task](https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task) về `D:/signora-smoke/models/`. SHA-256 phải là `e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8`, sai thì mã từ chối nạp.
2. **VieSign-10K:** tải từ Zenodo record 23610105, giải nén để có `data/VieSign10K/VieSign10K/video_raw/` ở thư mục cha của repo. Không sửa thư mục này. Đọc [thẻ dữ liệu](docs/data/data-card.md) về quyền sử dụng trước khi dùng.
3. **Kiểm manifest** khớp dữ liệu (nhóm `dev`):

   ```powershell
   uv run --no-sync python -m ml.data.manifests --data-root <...>/VieSign10K/VieSign10K --check
   ```

4. **Trích điểm mốc** (nhóm `app`), ra `D:/signora-derived/keypoints`. Dừng giữa chừng thì chạy lại lệnh cũ, clip đã xong được bỏ qua. Mã thoát 3 là còn việc, 75 là thiếu RAM.

   ```powershell
   uv run --no-sync python scripts/extract_batch.py benchmark
   uv run --no-sync python scripts/extract_batch.py run --partitions train,val
   uv run --no-sync python scripts/extract_batch.py run --partitions test --allow-test
   uv run --no-sync python scripts/extract_batch.py verify --partitions train,val
   ```

## 4. Huấn luyện và chấm điểm

Nhóm `ml`. Thử trước bằng dữ liệu tổng hợp, không cần VieSign:

```powershell
uv run --no-sync python -m ml.train.run_all --synthetic --stage validation --vocab evaluation-subset evaluation-447 app-demo
uv run --no-sync python -m ml.eval.freeze --synthetic
uv run --no-sync python -m ml.eval.score_test --synthetic
```

Với dữ liệu thật, bỏ `--synthetic`. Riêng lệnh `freeze` phải thêm `--recordings <mốc.csv> --videos <thư mục>`, hoặc `--no-recordings` khi chưa có video tự quay (không thêm sau được). Lệnh đầu tiên từ chối chạy khi thiếu `manifests/GATE_OPEN.json`, tệp do An ký sau khi xem tay dữ liệu, và khi mã còn thay đổi chưa commit. Bảng kết quả nằm ở `D:/signora-derived/runs/test/tables.md`. Giao thức: [docs/models/recognition.md](docs/models/recognition.md).

MLflow mặc định ghi vào sqlite ở `D:/signora-derived/mlflow`. Dùng máy chủ của Compose thì đặt `$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5001"`.

Tạo gói mô hình tổng hợp để thử API và app:

```powershell
uv run --no-sync python -m ml.train.synthetic_bundle --out D:/signora-derived/bundle-thu --samples D:/signora-derived/mau.json
```

## 5. Chạy dịch vụ

1. Chép `infra/.env.example` thành `infra/.env`, điền bốn mật khẩu và bốn thư mục: gói suy luận, video, model embedding, ảnh minh hoạ. Chưa có thì trỏ vào thư mục rỗng.
2. Khởi động cơ sở dữ liệu, build API và tạo bảng:

   ```powershell
   docker compose --env-file infra/.env -f infra/compose.yaml up -d --wait postgres mlflow
   docker compose --env-file infra/.env -f infra/compose.yaml build api
   docker compose --env-file infra/.env -f infra/compose.yaml run --rm migrate
   ```

3. Nạp danh mục tra cứu một lần (nhóm `api` hoặc môi trường có `psycopg`, `transformers`, `torch`):

   ```powershell
   $env:SIGNORA_DATABASE_URL = "postgresql://postgres:<mật khẩu>@127.0.0.1:5433/signora"
   python -m ml.retrieval_eval.fetch_model D:/signora-derived/models
   python scripts/seed_catalog.py --model-dir D:/signora-derived/models
   ```

4. Khởi động tất cả và kiểm:

   ```powershell
   docker compose --env-file infra/.env -f infra/compose.yaml up -d --wait
   curl.exe http://127.0.0.1:8000/readyz
   ```

Grafana ở `http://127.0.0.1:3001`, Prometheus ở `:9090`, MLflow ở `:5001`. Tắt bằng `docker compose --env-file infra/.env -f infra/compose.yaml down`; thêm `-v` sẽ xoá hết dữ liệu. Xử lý sự cố: `docs/ops/chay-local.md`. Kết quả chạy thử toàn hệ thống: `docs/ops/kiem-toan-he-thong.md`.

## 6. Chạy app

Nhóm `app`:

```powershell
$env:SIGNORA_MODEL = "D:/signora-smoke/models/holistic_landmarker.task"
uv run --no-sync python -m apps.desktop
```

App mặc định nối tới `http://127.0.0.1:8000`, tự nối lại khi API lên sau. Đóng gói `.exe`, phím tắt và lỗi thường gặp: `docs/desktop/README.md`.

## 7. Phát hành và lui bản

```powershell
powershell -ExecutionPolicy Bypass -File scripts\deploy.ps1 -Manifest releases\<phiên bản>.json
powershell -ExecutionPolicy Bypass -File scripts\rollback.ps1
```

Cách tạo release manifest, mã thoát và điều kiện bật CD tự động: `docs/ops/cd-rollback.md`.

## 8. Cấu trúc và tài liệu

| Thư mục | Nội dung |
|---|---|
| `src/signora/` | Mã dùng chung: hợp đồng, điểm mốc, đặc trưng, phân đoạn, gói suy luận, tra cứu |
| `ml/` | Audit, manifest, huấn luyện, chấm điểm |
| `services/api/`, `apps/desktop/`, `infra/` | API, app Windows, hạ tầng |
| `manifests/`, `releases/` | Danh sách clip và bản phát hành, không có binary |

| Tài liệu | |
|---|---|
| [Kiến trúc](docs/architecture.md) | Sơ đồ, giao thức, đánh đổi |
| [Thẻ dữ liệu](docs/data/data-card.md), [thẻ mô hình](docs/models/model-card.md) | Nguồn, giới hạn, kết quả |
| [Báo cáo](docs/report/bao-cao.md) | Báo cáo đồ án |
| [Ảnh minh hoạ](docs/illustrations/README.md) | Quy trình sinh và duyệt ảnh |
| [Kiểm máy sạch](docs/ops/kiem-may-sach.md), [cổng cuối](docs/ops/cong-cuoi.md) | Kịch bản kiểm app và danh sách cổng trước khi phát hành |

## 9. Quy tắc dữ liệu

- Không commit video, điểm mốc, trọng số, secret. Test chỉ dùng dữ liệu tổng hợp.
- Mọi clip của người thuộc SI447-test bị loại khỏi việc học, chuẩn hoá và chọn tham số.
- Video VieSign chỉ phát trong demo học tập trên máy cục bộ. Quyền từng clip chưa được xác minh.
