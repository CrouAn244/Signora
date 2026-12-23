"""Kết quả nhận diện, thông tin phiên bản và lỗi API."""

from enum import StrEnum
from typing import Literal, Self

from pydantic import Field, model_validator

from signora.contracts.sequence import Id, Strict

API_VERSION = "1.0"
CLIENT_VERSION = "1.0"
SUPPORTED_CLIENT_VERSIONS = ("1.0",)

ModelRole = Literal["evaluation", "app_demo"]
DataTier = Literal["core_si447", "supplemental_low_data"]


class SegmentStatus(StrEnum):
    ACCEPTED = "accepted"
    UNCERTAIN = "uncertain"
    INVALID_INPUT = "invalid_input"


class Candidate(Strict):
    label_id: int = Field(ge=0)
    label_vi: str = Field(min_length=1)
    score: float = Field(allow_inf_nan=False)
    data_tier: DataTier


class Timing(Strict):
    """Mili giây phía server. wait_ms: từ frame cuối của đoạn tới lúc chốt đoạn (theo t_ms)."""

    wait_ms: float = Field(default=0, ge=0)
    normalize_ms: float = Field(default=0, ge=0)
    infer_ms: float = Field(default=0, ge=0)
    total_ms: float = Field(default=0, ge=0)


class SegmentResult(Strict):
    """score là điểm mô hình, chưa hiệu chuẩn; không gọi là xác suất đúng.

    accepted: label_* và score bắt buộc, trùng top_k[0].
    uncertain: label_* vắng, top_k có ứng viên. invalid_input: label_*, score vắng, top_k rỗng.
    """

    session_id: Id
    segment_id: int = Field(ge=0)
    t_start_ms: int = Field(ge=0)
    t_end_ms: int = Field(ge=0)
    status: SegmentStatus
    label_id: int | None = None
    label_vi: str | None = None
    score: float | None = Field(default=None, allow_inf_nan=False)
    data_tier: DataTier | None = None
    top_k: list[Candidate] = Field(default_factory=list, max_length=10)
    reason: str | None = Field(default=None, max_length=200)
    bundle_version: str
    model_role: ModelRole
    timing: Timing = Timing()

    @model_validator(mode="after")
    def _check_status(self) -> Self:
        if self.t_end_ms < self.t_start_ms:
            raise ValueError("t_end_ms nhỏ hơn t_start_ms")
        labelled = (self.label_id, self.label_vi, self.data_tier)
        if self.status is SegmentStatus.ACCEPTED:
            if None in labelled or self.score is None or not self.top_k:
                raise ValueError("accepted cần nhãn, score và top_k")
            if self.top_k[0].label_id != self.label_id:
                raise ValueError("nhãn accepted phải trùng top_k[0]")
        elif labelled != (None, None, None):
            raise ValueError("chỉ accepted mới có nhãn")
        if self.status is SegmentStatus.UNCERTAIN and not self.top_k:
            raise ValueError("uncertain cần top_k")
        if self.status is SegmentStatus.INVALID_INPUT and (self.top_k or self.score is not None):
            raise ValueError("invalid_input không có top_k hay score")
        return self


class VersionInfo(Strict):
    api_version: str = API_VERSION
    supported_client_versions: list[str] = Field(
        default_factory=lambda: list(SUPPORTED_CLIENT_VERSIONS)
    )
    feature_schema_version: str = "kp-v1"
    extractor_version: str
    bundle_version: str
    model_role: ModelRole
    vocabulary_version: str
    vocabulary_size: int = Field(ge=1)
    training_manifest_hash: str


def incompatibilities(
    info: VersionInfo, *, client_version: str, schema_version: str, extractor_version: str
) -> list[str]:
    """Lý do client không dùng được với API/bundle; rỗng nghĩa là tương thích."""
    checks = [
        (client_version in info.supported_client_versions, "client_version", client_version),
        (schema_version == info.feature_schema_version, "schema_version", schema_version),
        (extractor_version == info.extractor_version, "extractor_version", extractor_version),
    ]
    return [f"{name}={value} không được hỗ trợ" for ok, name, value in checks if not ok]


class ErrorCode(StrEnum):
    INVALID_PAYLOAD = "invalid_payload"
    PAYLOAD_TOO_LARGE = "payload_too_large"
    INCOMPATIBLE = "incompatible"
    NOT_READY = "not_ready"
    NOT_FOUND = "not_found"
    BUFFER_OVERFLOW = "buffer_overflow"
    SESSION_LIMIT = "session_limit"
    PROTOCOL = "protocol"
    TIMEOUT = "timeout"
    INTERNAL = "internal"


class ApiError(Strict):
    """Thân lỗi REST và phần thân thông điệp error của WebSocket."""

    code: ErrorCode
    message: str
    details: list[str] = Field(default_factory=list)
