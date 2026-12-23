"""Giao diện trong tiến trình giữa các gói; bên dùng phụ thuộc vào đây, không vào bản cài đặt."""

from dataclasses import dataclass
from typing import Protocol

from signora.contracts.bundle import BundleManifest
from signora.contracts.lookup import LookupRequest, LookupResponse
from signora.contracts.results import Candidate, SegmentStatus
from signora.contracts.sequence import KeypointArrays


@dataclass(frozen=True, slots=True)
class Prediction:
    status: SegmentStatus
    top_k: tuple[Candidate, ...]  # điểm giảm dần; rỗng khi invalid_input
    reason: str | None = None
    normalize_ms: float = 0.0
    infer_ms: float = 0.0


class Recognizer(Protocol):
    """signora.bundle.load_bundle(path) trả về đối tượng này. An toàn khi gọi từ nhiều luồng."""

    @property
    def manifest(self) -> BundleManifest: ...

    def predict(self, sequence: KeypointArrays, top_k: int = 3) -> Prediction: ...


@dataclass(frozen=True, slots=True)
class Segment:
    segment_id: int
    sequence: KeypointArrays
    decided_t_ms: int  # t_ms của frame làm đoạn được chốt


class Segmenter(Protocol):
    """signora.segmentation.PauseSegmenter(config, width, height). Kết quả không phụ thuộc cách
    chia chunk. segment_id tăng dần trong một phiên, không quay lại sau reset."""

    def push(self, chunk: KeypointArrays) -> list[Segment]: ...

    def flush(self) -> list[Segment]: ...

    def reset(self) -> None: ...


class LookupService(Protocol):
    def lookup(self, request: LookupRequest) -> LookupResponse: ...
