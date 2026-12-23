"""Camera, bộ trích keypoint và clip tổng hợp: hình que vẽ bằng công thức, không có người thật."""

import math
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from apps.desktop.backend import Extractor
from signora.contracts.codec import NUM_POINTS, BoolArray, FloatArray
from signora.contracts.sequence import KeypointArrays
from tests.desktop.fake_api import EXTRACTOR

WIDTH, HEIGHT = 640, 480


@dataclass
class Marks:
    points: FloatArray
    mask: BoolArray


def _hand(points: FloatArray, start: int, wrist: tuple[float, float], side: int) -> None:
    points[start, :2] = wrist
    for finger in range(5):
        angle = math.radians(-90 + side * (finger - 2) * 20)
        for joint in range(1, 5):
            reach = 0.018 * joint + 0.012
            points[start + finger * 4 + joint, :2] = (
                wrist[0] + math.cos(angle) * reach,
                wrist[1] + math.sin(angle) * reach * WIDTH / HEIGHT,
            )


def figure(t: float) -> Marks:
    """Người đứng đối diện camera: tay trái của họ ở bên phải ảnh (chưa lật)."""
    points = np.zeros((NUM_POINTS, 3), dtype=np.float32)
    lift = 0.16 * (1 + math.sin(t * 2.2)) / 2
    pose = {
        **{0: (0.5, 0.22), 11: (0.62, 0.42), 12: (0.38, 0.42)},
        **{13: (0.70, 0.62), 14: (0.30, 0.62), 15: (0.66, 0.60 - lift), 16: (0.35, 0.52)},
        **{23: (0.58, 0.88), 24: (0.42, 0.88)},
    }
    for index, spot in pose.items():
        points[index, :2] = spot
    _hand(points, 25, pose[15], 1)
    _hand(points, 46, pose[16], -1)
    mask = np.zeros(NUM_POINTS, dtype=np.bool_)
    mask[[*pose, *range(25, NUM_POINTS)]] = True
    return Marks(points, mask)


def draw(marks: Marks, width: int = WIDTH, height: int = HEIGHT) -> Any:
    image = np.full((height, width, 3), (150, 138, 122), np.uint8)
    spots = [(int(p[0] * width), int(p[1] * height)) for p in marks.points]
    colour, skin = (92, 74, 58), (150, 176, 205)
    cv2.fillPoly(image, [np.array([spots[i] for i in (11, 12, 24, 23)])], colour)
    for chain in ((11, 13, 15), (12, 14, 16)):
        for a, b in pairwise(chain):
            cv2.line(image, spots[a], spots[b], colour, width // 20)
    cv2.circle(image, spots[0], width // 12, skin, -1)
    for wrist in (15, 16):
        cv2.circle(image, spots[wrist], width // 28, skin, -1)
    cv2.putText(image, "TRAI", (spots[13][0] + 12, spots[13][1]), 0, 0.7, (40, 40, 40), 2)
    return image


@dataclass
class SyntheticCamera:
    """seq của frame nằm ở pixel góc để bộ trích giả kiểm được thứ tự."""

    fps: float = 30.0
    unplugged: threading.Event = field(default_factory=threading.Event)
    started: float = field(default_factory=time.perf_counter)
    closed: bool = False

    def read(self) -> Any | None:
        time.sleep(1 / self.fps)
        if self.unplugged.is_set():
            return None
        return draw(figure(time.perf_counter() - self.started))

    def close(self) -> None:
        self.closed = True


@dataclass
class SyntheticExtractor:
    delay_s: float
    closed: list[bool]
    thread: int = field(default_factory=threading.get_ident)

    def process(self, frame_bgr: Any, t_ms: int) -> Marks:
        assert threading.get_ident() == self.thread, "extractor bị dùng khác luồng tạo"
        time.sleep(self.delay_s)
        return figure(t_ms / 1000)

    def close(self) -> None:
        self.closed.append(True)


@dataclass
class Video:
    arrays: KeypointArrays
    fps_nominal: float = 30.0


@dataclass
class SyntheticBackend:
    delay_s: float = 0.0
    video_frames: int = 40
    video_delay_s: float = 0.0
    error: Exception | None = None
    extractor_version: str = EXTRACTOR
    closed: list[bool] = field(default_factory=list)
    paths: list[Path] = field(default_factory=list)
    extracted_frames: int = 0

    def create(self) -> Extractor:
        if self.error:
            raise self.error
        return SyntheticExtractor(self.delay_s, self.closed)

    def extract_video(
        self,
        path: Path,
        *,
        progress: Callable[[int, int | None], None],
        cancelled: Callable[[], bool],
    ) -> Video:
        self.paths.append(path)
        if self.error:
            raise self.error
        marks = []
        for index in range(self.video_frames):
            if cancelled():
                raise RuntimeError("đã huỷ")
            time.sleep(self.video_delay_s)
            marks.append(figure(index / 30))
            self.extracted_frames += 1
            progress(index + 1, self.video_frames)
        return Video(
            KeypointArrays(
                np.stack([m.points for m in marks]),
                np.stack([m.mask for m in marks]),
                np.arange(len(marks), dtype=np.int64) * 33,
                WIDTH,
                HEIGHT,
            )
        )


def clip(suffix: str, seconds: float = 2.0) -> bytes:
    """Clip hình que. .mp4 dùng MPEG-4, .webm dùng VP8: cả hai có sẵn trong OpenCV."""
    codec = {".mp4": "mp4v", ".webm": "VP80"}[suffix]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path = Path(folder) / f"clip{suffix}"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*codec), 25, (WIDTH, HEIGHT))
        assert writer.isOpened(), f"OpenCV không ghi được {codec}"
        for index in range(int(seconds * 25)):
            writer.write(draw(figure(index / 25)))
        writer.release()
        return path.read_bytes()


def step_image(t: float) -> bytes:
    ok, data = cv2.imencode(".png", draw(figure(t)))
    assert ok
    return bytes(data)
