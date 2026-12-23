"""Trích keypoint từ tệp video, dùng đúng FrameExtractor của đường camera."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from signora.contracts.sequence import KeypointArrays
from signora.keypoints.extractor import FrameExtractor
from signora.keypoints.landmarks import RAW_SHAPES, FrameLandmarks, RawLandmarks

MAX_FPS = 240.0  # trùng trần fps_nominal của KeypointSequence
MAX_GAP_MS = 5_000.0  # nhảy xa hơn thì coi timestamp decoder là hỏng

TimestampSource = Literal["decoder", "fps", "mixed"]


class VideoError(ValueError):
    """Clip không dùng được. `code`: not_found, open_failed, no_frames, bad_fps, size_changed."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class ExtractionCancelledError(Exception):
    """Bên gọi yêu cầu huỷ."""


@dataclass(frozen=True, slots=True)
class ExtractedVideo:
    arrays: KeypointArrays
    fps_nominal: float
    raw: RawLandmarks  # mỗi khối [T, ...] theo RAW_SHAPES
    timestamp_source: TimestampSource
    frames_metadata: int | None  # số frame container khai báo, chỉ là ước lượng


class FrameClock:
    """Timestamp ms tăng nghiêm ngặt, frame đầu là 0.

    Lấy timestamp decoder khi nó hữu hạn, tăng và không nhảy quá MAX_GAP_MS; frame nào không đạt
    thì cộng một chu kỳ theo fps. Khoảng trống thật (frame rate biến thiên) được giữ nguyên.
    """

    def __init__(self, fps: float | None) -> None:
        self._period = 1000.0 / fps if fps else None
        self._base = 0.0
        self._exact = 0.0
        self._last = -1
        self._steps = 0
        self._repaired = 0

    def next(self, decoder_ms: float) -> int:
        if self._last < 0:
            self._base = decoder_ms if math.isfinite(decoder_ms) else 0.0
            self._last = 0
            return 0
        self._steps += 1
        exact = decoder_ms - self._base
        trusted = math.isfinite(exact) and 0 < exact - self._exact <= MAX_GAP_MS
        if not trusted or round(exact) <= self._last:
            if self._period is None:
                raise VideoError("bad_fps", "clip không có cả timestamp lẫn fps hợp lệ")
            self._repaired += 1
            exact = self._exact + self._period
        self._exact = exact
        self._last = max(self._last + 1, round(exact))
        return self._last

    @property
    def source(self) -> TimestampSource:
        if self._repaired == 0:
            return "decoder"
        return "fps" if self._repaired == self._steps else "mixed"


def _nominal_fps(metadata: float | None, t_ms: list[int]) -> float:
    if metadata is not None:
        return metadata
    if len(t_ms) < 2:
        raise VideoError("bad_fps", "clip không có fps hợp lệ")
    return min(MAX_FPS, 1000.0 / float(np.median(np.diff(t_ms))))


def stack_frames(
    frames: list[FrameLandmarks], t_ms: list[int], width: int, height: int
) -> tuple[KeypointArrays, RawLandmarks]:
    arrays = KeypointArrays(
        np.stack([f.points for f in frames]),
        np.stack([f.mask for f in frames]),
        np.array(t_ms, dtype=np.int64),
        width,
        height,
    )
    return arrays, {name: np.stack([f.raw[name] for f in frames]) for name in RAW_SHAPES}


def extract_video(
    path: str | Path,
    model_bytes: bytes,
    *,
    progress: Callable[[int, int | None], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> ExtractedVideo:
    """progress(số frame xong, tổng ước lượng hoặc None); cancelled() được hỏi trước mỗi frame."""
    import cv2

    path = Path(path)
    if not path.is_file():
        raise VideoError("not_found", f"không thấy tệp video: {path.name}")
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not capture.isOpened():
            raise VideoError("open_failed", f"không mở được video: {path.name}")
        fps_raw = float(capture.get(cv2.CAP_PROP_FPS))
        fps = fps_raw if 0 < fps_raw <= MAX_FPS else None
        count_raw = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        total = int(count_raw) if 0 < count_raw < 1e9 else None
        clock = FrameClock(fps)
        frames: list[FrameLandmarks] = []
        t_ms: list[int] = []
        size: tuple[int, int] | None = None
        with FrameExtractor(model_bytes) as extractor:
            while True:
                if cancelled is not None and cancelled():
                    raise ExtractionCancelledError
                ok, frame = capture.read()
                if not ok:
                    break
                height, width = frame.shape[:2]
                if size is None:
                    size = (width, height)
                elif size != (width, height):
                    raise VideoError(
                        "size_changed", f"video đổi kích thước giữa chừng: {path.name}"
                    )
                # Sau read(), POS_MSEC là timestamp của frame vừa đọc.
                t_ms.append(clock.next(float(capture.get(cv2.CAP_PROP_POS_MSEC))))
                frames.append(extractor.process(frame, t_ms[-1]))
                if progress is not None:
                    progress(len(frames), total)
    finally:
        capture.release()
    if size is None:
        raise VideoError("no_frames", f"video không có frame đọc được: {path.name}")
    arrays, raw = stack_frames(frames, t_ms, *size)
    return ExtractedVideo(arrays, _nominal_fps(fps, t_ms), raw, clock.source, total)
