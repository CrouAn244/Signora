"""Dữ liệu tổng hợp cho test keypoint: landmark giả có toạ độ biết trước và video vẽ bằng cv2."""

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from signora.keypoints import RAW_SHAPES, ExtractedVideo, FrameLandmarks, RawLandmarks, project
from signora.keypoints.video import stack_frames

MODEL = Path(os.environ.get("SIGNORA_HOLISTIC_MODEL", "D:/signora-smoke/models"))
MODEL = MODEL / "holistic_landmarker.task" if MODEL.is_dir() else MODEL
needs_model = pytest.mark.skipif(not MODEL.is_file(), reason="không có holistic_landmarker.task")


def raw_frame(seed: int = 0, *, left: bool = True, right: bool = True) -> RawLandmarks:
    rng = np.random.default_rng(seed)
    raw = {name: rng.random(shape, dtype=np.float32) for name, shape in RAW_SHAPES.items()}
    raw["pose_visibility"][:] = 0.9
    for present, side in ((left, "left_hand"), (right, "right_hand")):
        if not present:
            raw[side][:] = np.nan
            raw[f"{side}_world"][:] = np.nan
    return raw


def fake_video(frames: int = 5) -> ExtractedVideo:
    items = []
    for i in range(frames):
        raw = raw_frame(i, left=i % 2 == 0)
        items.append(FrameLandmarks(*project(raw), raw))
    arrays, raw = stack_frames(items, [40 * i for i in range(frames)], 640, 480)
    return ExtractedVideo(arrays, 25.0, raw, "decoder", frames)


def points(count: int, base: float, visibility: float | None = 0.9) -> list[Any]:
    return [
        SimpleNamespace(x=base + i, y=-base - i, z=0.5, visibility=visibility, presence=0.7)
        for i in range(count)
    ]


class FakeExtractor:
    """Thay FrameExtractor: toạ độ suy ra từ độ sáng frame, ghi lại timestamp nhận được."""

    seen: list[int]

    def __init__(self, model_bytes: bytes) -> None:
        type(self).seen = []

    def __enter__(self) -> "FakeExtractor":
        return self

    def __exit__(self, *_: object) -> None: ...

    def process(self, frame: Any, t_ms: int) -> FrameLandmarks:
        type(self).seen.append(t_ms)
        raw = raw_frame(len(self.seen), left=len(self.seen) % 2 == 0)
        raw["pose"][:] = float(frame.mean()) / 255
        return FrameLandmarks(*project(raw), raw)


def make_video(
    path: Path, *, frames: int = 12, fps: float = 25.0, size: tuple[int, int] = (96, 64)
) -> Path:
    cv2 = pytest.importorskip("cv2")
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*("VP80" if path.suffix == ".webm" else "mp4v"))
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)
    assert writer.isOpened()
    for i in range(frames):
        writer.write(np.full((size[1], size[0], 3), 10 + 15 * i, np.uint8))
    writer.release()
    return path
