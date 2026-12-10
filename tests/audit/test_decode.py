"""Decoder doubles cover uncertain stops; actual codecs use synthetic patterns only."""

from pathlib import Path
from typing import Any

import pytest
from test_viesign import api


class Capture:
    def __init__(self, count: int, fps: float = 20, opened: bool = True) -> None:
        self.count = count
        self.fps = fps
        self.opened = opened
        self.position = 0
        self.released = False

    def isOpened(self) -> bool:
        return self.opened

    def get(self, prop: int) -> float:
        return {1: self.count, 2: self.fps, 3: 32, 4: 24}.get(prop, 0)

    def getBackendName(self) -> str:
        return "synthetic"

    def read(self) -> tuple[bool, Any]:
        self.position += 1
        return (True, self.position) if self.position <= 8 else (False, None)

    def release(self) -> None:
        self.released = True


class CV:
    CAP_PROP_FRAME_COUNT = 1
    CAP_PROP_FPS = 2
    CAP_PROP_FRAME_WIDTH = 3
    CAP_PROP_FRAME_HEIGHT = 4
    CAP_PROP_FOURCC = 5
    CAP_PROP_ORIENTATION_META = 6
    CAP_PROP_ORIENTATION_AUTO = 7

    def __init__(self, count: int, fps: float = 20, opened: bool = True) -> None:
        self.count, self.fps, self.opened = count, fps, opened

    def VideoCapture(self, path: str) -> Capture:
        return Capture(self.count, self.fps, self.opened)


@pytest.mark.parametrize(
    ("count", "fps", "opened", "status", "duration"),
    [
        (8, 20, True, "expected_stop", 0.4),
        (99, 20, True, "unverified_stop", 0.4),
        (0, float("nan"), True, "unverified_stop", None),
        (8, 20, False, "open_error", None),
    ],
)
def test_decode_count_fps_and_second_pass_positions(
    count: int, fps: float, opened: bool, status: str, duration: float | None
) -> None:
    result = api().decode_video(
        Path("synthetic.mp4"), cv=CV(count, fps, opened), hasher=lambda frame: f"{frame:016x}"
    )
    assert result["decode_status"] == status
    assert result["duration_estimate"] == duration
    if opened:
        assert result["frames_decoded"] == 8
        assert result["signature_indices"] == [2, 4, 6]
        assert result["dhash"] == ["0000000000000003", "0000000000000005", "0000000000000007"]


def test_zero_frames_and_explicit_read_error() -> None:
    class Empty(Capture):
        def read(self) -> tuple[bool, Any]:
            return False, None

    class Broken(Capture):
        def read(self) -> tuple[bool, Any]:
            raise RuntimeError("synthetic decoder failure")

    class Factory(CV):
        kind: type[Capture] = Empty

        def VideoCapture(self, path: str) -> Capture:
            return self.kind(8)

    cv = Factory(8)
    assert api().decode_video(Path("empty.mp4"), cv=cv)["decode_status"] == "zero_frames"
    cv.kind = Broken
    assert api().decode_video(Path("broken.mp4"), cv=cv)["decode_status"] == "read_error"


@pytest.mark.parametrize(("suffix", "codec"), [(".mp4", "mp4v"), (".webm", "VP80")])
def test_real_synthetic_video_unicode_path(tmp_path: Path, suffix: str, codec: str) -> None:
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    root = tmp_path / "tổng hợp"
    root.mkdir()
    path = root / ("pattern" + suffix)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), 20, (64, 48))
    assert writer.isOpened(), f"fixture writer failed: {codec}"
    try:
        for i in range(20):
            frame = np.zeros((48, 64, 3), dtype=np.uint8)
            frame[:, (i * 2) % 48 : (i * 2) % 48 + 16] = 255
            writer.write(frame)
    finally:
        writer.release()
    assert path.stat().st_size > 0
    result = api().decode_video(path)
    assert result["frames_decoded"] == 20
    assert result["decode_status"] == "expected_stop"
    assert result["signature_indices"] == [5, 10, 15]
    assert result["signature_status"] == "complete"
    assert len(set(result["dhash"])) >= 2


def test_real_reencoding_candidate_and_different_content(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    rows = []
    for name, codec, reverse in [
        ("same.mp4", "mp4v", False),
        ("same.webm", "VP80", False),
        ("different.mp4", "mp4v", True),
    ]:
        path = tmp_path / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), 20, (64, 48))
        assert writer.isOpened()
        try:
            for i in range(20):
                gradient = np.tile(((np.arange(64, dtype=np.uint8) + i * 2) % 64) * 3, (48, 1))
                if reverse:
                    gradient = gradient[:, ::-1]
                writer.write(np.repeat(gradient[:, :, None], 3, axis=2))
        finally:
            writer.release()
        decoded = api().decode_video(path)
        assert decoded["frames_decoded"] == 20
        assert len(set(decoded["dhash"])) >= 2
        rows.append(dict(relative_path=name, **decoded))
    result = api().visual_candidates(rows)
    assert [(p["left"], p["right"]) for p in result["pairs"]] == [("same.mp4", "same.webm")]
    assert result["pairs"][0]["status"] == "unreviewed_candidate"
