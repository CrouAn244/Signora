"""Lõi nhận diện dùng chung REST và WebSocket: một bundle đóng băng suốt đời tiến trình."""

import asyncio
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from services.api.errors import ApiFailure
from services.api.metrics import Metrics
from services.api.settings import Settings
from signora.contracts.bundle import BundleManifest, SegmentationConfig
from signora.contracts.codec import LEFT_HAND_SLICE, NUM_POINTS, POSE_SLICE, RIGHT_HAND_SLICE
from signora.contracts.interfaces import Prediction, Recognizer, Segmenter
from signora.contracts.results import ErrorCode, SegmentResult, SegmentStatus, Timing, VersionInfo
from signora.contracts.sequence import KeypointArrays

SegmenterFactory = Callable[[SegmentationConfig, int, int], Segmenter]


class BundleRejected(Exception):
    """Bundle nạp được nhưng không đúng role/extractor mà bản triển khai yêu cầu."""


def check_expected(manifest: BundleManifest, settings: Settings) -> None:
    pairs = [
        ("model_role", manifest.model_role, settings.expected_role),
        ("extractor_version", manifest.extractor_version, settings.expected_extractor),
    ]
    for name, actual, expected in pairs:
        if expected is not None and actual != expected:
            raise BundleRejected(f"{name} của bundle là {actual}, bản triển khai cần {expected}")


def warmup_sequence() -> KeypointArrays:
    """Người tổng hợp đứng thẳng, hai tay vẫy trước ngực trong 2 giây; chỉ để chạy thử mô hình."""
    frames = 60
    phase = np.linspace(0, 4 * np.pi, frames)
    points = np.zeros((frames, NUM_POINTS, 3), dtype=np.float32)
    points[:, POSE_SLICE, :2] = (0.5, 0.25)
    # vai, khuỷu, cổ tay, hông: chỉ số pose của MediaPipe, trái trước phải
    for left, x, y in ((11, 0.1, 0.4), (13, 0.13, 0.55), (15, 0.08, 0.6), (23, 0.07, 0.8)):
        points[:, left, :2] = (0.5 + x, y)
        points[:, left + 1, :2] = (0.5 - x, y)
    for hand, wrist in ((LEFT_HAND_SLICE, 15), (RIGHT_HAND_SLICE, 16)):
        points[:, wrist, 1] -= 0.1 * np.sin(phase)
        fingers = np.stack([np.arange(21) % 5 * 0.01, np.arange(21) // 5 * -0.015], axis=1)
        points[:, hand, :2] = points[:, wrist, None, :2] + fingers
    mask = np.ones((frames, NUM_POINTS), dtype=np.bool_)
    return KeypointArrays(points, mask, np.arange(frames, dtype=np.int64) * 33, 640, 480)


class Engine:
    def __init__(
        self,
        settings: Settings,
        recognizer: Recognizer,
        segmenter_factory: SegmenterFactory | None,
        metrics: Metrics,
    ) -> None:
        check_expected(recognizer.manifest, settings)
        self.settings = settings
        self.metrics = metrics
        self.manifest = recognizer.manifest
        self.version: VersionInfo = recognizer.manifest.version_info()
        self.segmenter_factory = segmenter_factory
        self._recognizer = recognizer
        self._executor = ThreadPoolExecutor(settings.infer_threads, "signora-infer")
        metrics.set_bundle(self.manifest)

    def warm_up(self) -> None:
        prediction = self._recognizer.predict(warmup_sequence(), self.settings.top_k)
        if prediction.status is SegmentStatus.INVALID_INPUT:
            raise RuntimeError("chuỗi chạy thử bị từ chối nên mô hình chưa được chạy")

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    async def run[T](self, work: Callable[..., T], *args: object) -> T:
        """Chạy trong threadpool suy luận. Huỷ/hết giờ bỏ kết quả ngay; luồng đang chạy vẫn chiếm
        chỗ tới khi xong nên số luồng thật không vượt infer_threads."""
        future = asyncio.get_running_loop().run_in_executor(self._executor, work, *args)
        try:
            async with asyncio.timeout(self.settings.infer_timeout_s):
                return await future
        except TimeoutError as error:
            raise ApiFailure(ErrorCode.TIMEOUT, "Suy luận quá thời hạn") from error

    async def recognize(
        self,
        arrays: KeypointArrays,
        *,
        transport: str,
        session_id: str,
        segment_id: int,
        received_at: float,
        wait_ms: float = 0,
    ) -> SegmentResult:
        """received_at: time.perf_counter() lúc server nhận xong dữ liệu làm đoạn được chốt."""
        prediction = await self.run(self._recognizer.predict, arrays, self.settings.top_k)
        timing = Timing(
            wait_ms=wait_ms,
            normalize_ms=prediction.normalize_ms,
            infer_ms=prediction.infer_ms,
            total_ms=(time.perf_counter() - received_at) * 1000,
        )
        result = self._result(prediction, arrays, session_id, segment_id, timing)
        self.metrics.observe_segment(transport, result.status.value, timing)
        return result

    def _result(
        self,
        prediction: Prediction,
        arrays: KeypointArrays,
        session_id: str,
        segment_id: int,
        timing: Timing,
    ) -> SegmentResult:
        best = prediction.top_k[0] if prediction.top_k else None
        accepted = best if prediction.status is SegmentStatus.ACCEPTED else None
        return SegmentResult(
            session_id=session_id,
            segment_id=segment_id,
            t_start_ms=int(arrays.t_ms[0]),
            t_end_ms=int(arrays.t_ms[-1]),
            status=prediction.status,
            label_id=accepted.label_id if accepted else None,
            label_vi=accepted.label_vi if accepted else None,
            data_tier=accepted.data_tier if accepted else None,
            score=best.score if best else None,
            top_k=list(prediction.top_k),
            reason=prediction.reason[:200] if prediction.reason else None,
            bundle_version=self.manifest.bundle_version,
            model_role=self.manifest.model_role,
            timing=timing,
        )
