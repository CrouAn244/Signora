import math
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from signora.keypoints import ExtractionCancelledError, VideoError, extract_video, video
from signora.keypoints.video import FrameClock
from tests.keypoints.kp_fixtures import FakeExtractor, make_video


def run(fps: float | None, decoder: list[float]) -> tuple[list[int], str]:
    clock = FrameClock(fps)
    return [clock.next(value) for value in decoder], clock.source


def test_clock_uses_decoder_and_keeps_variable_gaps() -> None:
    assert run(30, [100, 133.4, 166.7, 400]) == ([0, 33, 67, 300], "decoder")


def test_clock_falls_back_to_fps_when_decoder_is_dead() -> None:
    times, source = run(30, [0.0] * 31)
    assert source == "fps"
    assert times[-1] == 1000  # không trôi do làm tròn từng bước
    assert run(25, [math.nan] * 3) == ([0, 40, 80], "fps")


@pytest.mark.parametrize("bad", [40.0, 10.0, -5.0, 1e9, math.inf, math.nan])
def test_clock_repairs_single_bad_timestamp(bad: float) -> None:
    times, source = run(25, [0, 40, bad, 120, 160])
    assert times == [0, 40, 80, 120, 160]
    assert source == "mixed"


def test_clock_is_strict_when_steps_round_together() -> None:
    times, _ = run(240, [i * 0.4 for i in range(50)])
    assert all(b > a for a, b in pairwise(times))


def test_clock_without_any_source_fails() -> None:
    with pytest.raises(VideoError) as error:
        run(None, [0, 0])
    assert error.value.code == "bad_fps"


@pytest.mark.parametrize("suffix", [".mp4", ".webm"])
def test_extract_video_from_accented_path(
    suffix: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(video, "FrameExtractor", FakeExtractor)
    path = make_video(tmp_path / "thư mục có dấu" / f"ký hiệu{suffix}")
    progress: list[tuple[int, int | None]] = []
    result = extract_video(path, b"", progress=lambda n, total: progress.append((n, total)))
    assert len(result.arrays) == 12
    assert (result.arrays.width, result.arrays.height) == (96, 64)
    assert result.fps_nominal == pytest.approx(25)
    assert result.timestamp_source == "decoder"
    assert result.arrays.t_ms.tolist() == [40 * i for i in range(12)] == FakeExtractor.seen
    assert [n for n, _ in progress] == list(range(1, 13))
    brightness = result.arrays.points[:, 0, 0] * 255
    # Đúng frame, đúng thứ tự (codec làm lệch vài mức sáng, mỗi frame cách nhau 15).
    np.testing.assert_allclose(brightness, 10 + 15 * np.arange(12), atol=6)
    assert result.arrays.mask[:, 25].tolist() == [False, True] * 6
    assert result.raw["face"].shape == (12, 478, 3)


def test_bad_inputs_have_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("cv2")
    monkeypatch.setattr(video, "FrameExtractor", FakeExtractor)
    broken = tmp_path / "hỏng.mp4"
    broken.write_bytes(b"khong phai video" * 100)
    for path, code in ((tmp_path / "không có.mp4", "not_found"), (broken, "open_failed")):
        with pytest.raises(VideoError) as error:
            extract_video(path, b"")
        assert error.value.code == code


def test_cancel_stops_early(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(video, "FrameExtractor", FakeExtractor)
    path = make_video(tmp_path / "a.mp4")
    with pytest.raises(ExtractionCancelledError):
        extract_video(path, b"", cancelled=lambda: len(FakeExtractor.seen) >= 3)
    assert len(FakeExtractor.seen) == 3
