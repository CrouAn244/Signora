"""Cấu hình chạy của app: địa chỉ API, thời hạn, thư mục làm việc không dấu."""

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

DEFAULT_API_URL = "http://127.0.0.1:8000"
MODEL_NAME = "holistic_landmarker.task"


@dataclass(frozen=True, slots=True)
class Settings:
    api_url: str = DEFAULT_API_URL
    connect_timeout_s: float = 3.0
    request_timeout_s: float = 20.0
    stream_close_timeout_s: float = 10.0
    camera_index: int = 0
    camera_stall_s: float = 6.0
    countdown_s: int = 3

    def __post_init__(self) -> None:
        parts = urlsplit(self.api_url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"Địa chỉ API không hợp lệ: {self.api_url}")

    @property
    def stream_url(self) -> str:
        return "ws" + self.api_url.rstrip("/").removeprefix("http") + "/v1/stream"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            api_url=os.environ.get("SIGNORA_API_URL", DEFAULT_API_URL),
            camera_index=int(os.environ.get("SIGNORA_CAMERA", "0")),
        )


def app_dir() -> Path:
    """Thư mục chứa tài nguyên: thư mục _internal của bản onedir, hoặc apps/desktop khi chạy mã."""
    frozen = getattr(sys, "_MEIPASS", None)
    return Path(frozen) if frozen else Path(__file__).resolve().parent


def model_path() -> Path:
    override = os.environ.get("SIGNORA_MODEL")
    return Path(override) if override else app_dir() / "assets" / MODEL_NAME


def ensure_ascii_cwd() -> Path:
    """MediaPipe làm sập tiến trình nếu cwd có dấu tiếng Việt (SN-001): chuyển sang chỗ không dấu.

    Gọi lại trước mỗi lần tạo extractor vì hộp thoại của Windows có thể đổi cwd.
    """
    if str(Path.cwd()).isascii():
        return Path.cwd()
    candidates = [Path(sys.executable).resolve().parent]
    for variable in ("PROGRAMDATA", "PUBLIC", "SYSTEMDRIVE"):
        if root := os.environ.get(variable):
            candidates.append(Path(root + "\\") / "Signora")
    for candidate in candidates:
        if not str(candidate).isascii():
            continue
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            os.chdir(candidate)
        except OSError:
            continue
        return candidate
    raise RuntimeError("Không tìm được thư mục làm việc không dấu cho MediaPipe")
