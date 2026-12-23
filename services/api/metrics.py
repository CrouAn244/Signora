"""Chỉ số Prometheus. Nhãn chỉ nhận tập giá trị cố định; không có session_id, entry_id, văn bản."""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from signora.contracts.bundle import BundleManifest
from signora.contracts.results import SegmentStatus, Timing

LATENCY = (0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.6, 0.75, 1, 2.5, 5, 10)


class Metrics:
    """Registry riêng cho từng app để test tạo nhiều app không trùng tên."""

    def __init__(self) -> None:
        self.registry = registry = CollectorRegistry()
        self.http_requests = Counter(
            "signora_http_requests", "Request theo route", ["route", "status"], registry=registry
        )
        self.http_seconds = Histogram(
            "signora_http_request_duration_seconds",
            "Thời gian xử lý request",
            ["route"],
            buckets=LATENCY,
            registry=registry,
        )
        self.stage_seconds = Histogram(
            "signora_stage_duration_seconds",
            "Thời gian từng khâu nhận diện (wait tính theo thời gian chuỗi, còn lại phía server)",
            ["transport", "stage"],
            buckets=LATENCY,
            registry=registry,
        )
        self.segments = Counter(
            "signora_segments", "Đoạn đã trả kết quả", ["transport", "status"], registry=registry
        )
        self.errors = Counter(
            "signora_errors", "Lỗi theo mã ApiError", ["transport", "code"], registry=registry
        )
        self.frames = Counter("signora_frames", "Frame đã nhận", ["transport"], registry=registry)
        self.frames_missing = Counter(
            "signora_frames_missing", "Frame thiếu theo seq", ["transport"], registry=registry
        )
        self.ws_connections = Gauge(
            "signora_ws_connections", "Kết nối WebSocket đang mở", registry=registry
        )
        self.ws_sessions = Gauge(
            "signora_ws_sessions", "Phiên streaming đang mở", registry=registry
        )
        self.ws_sessions_closed = Counter(
            "signora_ws_sessions_closed", "Phiên đã đóng", ["reason"], registry=registry
        )
        self.ws_backlog = Gauge(
            "signora_ws_backlog_frames", "Frame đã nhận, chưa xử lý xong", registry=registry
        )
        self.ready = Gauge(
            "signora_ready", "Kết quả lần gọi /readyz gần nhất", ["check"], registry=registry
        )
        self.bundle_info = Gauge(
            "signora_bundle_info",
            "Bundle đang phục vụ",
            ["bundle_version", "model_role", "vocabulary_version"],
            registry=registry,
        )
        # Khởi tạo về 0 để tỷ lệ uncertain không thành "không có dữ liệu" khi chưa có ca nào.
        for transport in ("rest", "ws"):
            for status in SegmentStatus:
                self.segments.labels(transport, status.value)

    def set_bundle(self, manifest: BundleManifest) -> None:
        self.bundle_info.labels(
            manifest.bundle_version, manifest.model_role, manifest.vocabulary_version
        ).set(1)

    def observe_segment(self, transport: str, status: str, timing: Timing) -> None:
        self.segments.labels(transport, status).inc()
        stages = {
            "wait": timing.wait_ms,
            "normalize": timing.normalize_ms,
            "infer": timing.infer_ms,
            "total": timing.total_ms,
        }
        for stage, value in stages.items():
            if transport == "ws" or stage != "wait":
                self.stage_seconds.labels(transport, stage).observe(value / 1000)
