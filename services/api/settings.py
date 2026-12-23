"""Cấu hình API từ biến môi trường SIGNORA_*."""

import os
from collections.abc import Mapping
from ipaddress import ip_address
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from signora.contracts.results import ModelRole

ENV_PREFIX = "SIGNORA_"


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


class Settings(BaseModel):
    """Mỗi trường đọc từ SIGNORA_<TÊN TRƯỜNG VIẾT HOA>; biến vắng hoặc rỗng thì dùng mặc định."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65_535)
    # Chỉ đặt trong image: container phải nghe 0.0.0.0, còn cổng do compose bind 127.0.0.1.
    in_container: bool = False
    # Tên host nội bộ được phép ngoài loopback, cách nhau bằng dấu phẩy (Prometheus gọi "api").
    allowed_hosts: str = ""

    bundle_dir: Path | None = None
    # sha256 của bundle.json lấy từ release manifest; đặt thì bundle khác digest bị từ chối nạp.
    expected_digest: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")
    expected_role: ModelRole | None = None
    expected_extractor: str | None = None
    database_url: SecretStr | None = None
    media_dir: Path | None = None  # chứa trực tiếp các tệp video
    model_dir: Path | None = None  # model embedding; thiếu thì tra cứu mất gợi ý ngữ nghĩa
    illustration_dir: Path | None = None  # snapshot ảnh minh hoạ đã duyệt
    log_level: str = Field(default="INFO", pattern="^(INFO|WARNING|ERROR)$")

    top_k: int = Field(default=3, ge=1, le=10)
    infer_threads: int = Field(default=2, ge=1, le=16)
    infer_timeout_s: float = Field(default=20, gt=0)
    max_pending_requests: int = Field(default=8, ge=1)
    body_timeout_s: float = Field(default=15, gt=0)

    ws_max_connections: int = Field(default=8, ge=1)
    ws_max_sessions: int = Field(default=4, ge=1)
    ws_backlog_frames: int = Field(default=300, ge=60)  # 10 giây ở 30 fps
    ws_backlog_wait_s: float = Field(default=2, ge=0)
    ws_hello_timeout_s: float = Field(default=10, gt=0)
    ws_session_idle_s: float = Field(default=30, gt=0)
    ws_connection_idle_s: float = Field(default=600, gt=0)
    ws_send_timeout_s: float = Field(default=10, gt=0)

    @model_validator(mode="after")
    def _loopback_only(self) -> Self:
        if not self.in_container and not is_loopback(self.host):
            raise ValueError("SIGNORA_HOST phải là địa chỉ loopback")
        return self

    @property
    def internal_hosts(self) -> frozenset[str]:
        return frozenset(h.strip().lower() for h in self.allowed_hosts.split(",") if h.strip())

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Self:
        source = os.environ if environ is None else environ
        values = {
            name: value
            for name in cls.model_fields
            if (value := source.get(ENV_PREFIX + name.upper(), "").strip())
        }
        return cls.model_validate(values)
