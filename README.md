# Signora

Hệ thống hỗ trợ giao tiếp hai chiều giữa ngôn ngữ ký hiệu Việt Nam và văn bản tiếng Việt (đồ án môn học).

- Ký hiệu → chữ: app desktop Windows (PySide6) trích keypoint bằng MediaPipe, gửi tới API FastAPI để nhận diện.
- Chữ → ký hiệu: tra cứu từ điển, trả về video mẫu và ảnh minh hoạ từng bước.

Phát triển dùng uv **0.13.6**, Python **3.12.16** (x64 Windows hoặc Linux).
Chạy từ gốc checkout; `uv sync` cài cả package `signora` editable từ `uv.lock`:

Git phải được cài và có trong `PATH` để chạy test chính sách ignore trên dev/CI.

```sh
uv python install 3.12.16
uv lock --check
uv sync --locked --no-default-groups --group dev
uv run --no-sync python scripts/smoke_profile.py --profile dev
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy
uv run --no-sync pytest -q
```

Chọn đúng một profile runtime; mỗi lệnh sync dưới đây thay môi trường hiện tại,
loại gói không thuộc profile. Đặt `UV_PROJECT_ENVIRONMENT` sang đường dẫn môi trường
riêng trước khi sync nếu cần giữ các profile đồng thời. Sau kiểm runtime, sync lại
nhóm `dev` bằng lệnh trên để chạy cổng kiểm.

| Profile | Lệnh sync | Smoke |
|---|---|---|
| Windows app | `uv sync --locked --no-default-groups --group app` | `--profile win-app` |
| Windows ML (GPU CUDA 12.8) | `uv sync --locked --no-default-groups --group ml` | `--profile win-ml` |
| Linux API (CPU) | `uv sync --locked --no-default-groups --group api` | `--profile linux-api` |

Linux API: `uv run --no-sync python scripts/smoke_profile.py --profile linux-api`.
Windows ML: `uv run --no-sync python scripts/smoke_profile.py --profile win-ml`.
Smoke kiểm phiên bản, backend, phép toán tổng hợp và các gói phải vắng mặt;
thoát khác 0 khi lỗi. Không tải model, tạo landmarker hay mở camera.

MediaPipe có thể crash nếu cwd chứa dấu tiếng Việt. Windows app phải chạy từ
thư mục ASCII có sẵn, ví dụ `D:/signora-smoke`, bằng interpreter và script tuyệt đối.
Ví dụ PowerShell sau sync app (nếu dùng môi trường riêng, thay đường dẫn interpreter):

```powershell
$smokePython = (Resolve-Path '.venv/Scripts/python.exe').Path
$smokeScript = (Resolve-Path 'scripts/smoke_profile.py').Path
Push-Location 'D:/signora-smoke'
try { & $smokePython -B $smokeScript --profile win-app } finally { Pop-Location }
```

Mã dùng chung nằm trong `src/signora/`; `ml/`, `services/api/`, `apps/desktop/`
và `infra/` giữ các thành phần theo vai trò. Xem README từng thư mục để biết chủ trì.
CI chạy lint/typecheck, test nhẹ Ubuntu/Windows và smoke Linux API trên push/PR
vào `develop`.

Dữ liệu, video, keypoint và checkpoint không lưu trong repo này.
Giữ dữ liệu gốc trong thư mục `data/` ngoài Git của workspace; không sửa dữ liệu
gốc khi chạy test. Test chỉ dùng fixture tổng hợp nhỏ; không đưa dữ liệu người thật
vào fixture hoặc log. Mọi video của signer SI447-test bị loại khỏi học, fitting
chuẩn hoá và chọn tham số. Artifact/model/binary đặt ngoài Git; `manifests/` và
`releases/` chỉ giữ manifest được phép chia sẻ.
