"""Chạy MediaPipe thật trên ảnh tổng hợp; bỏ qua khi máy không có gói hoặc model."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from signora.keypoints import AssetError, FrameExtractor, extract_video, load_model
from tests.keypoints.kp_fixtures import MODEL, make_video, needs_model

ROOT = Path(__file__).resolve().parents[2]


def test_wrong_model_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "x.task"
    path.write_bytes(b"sai")
    with pytest.raises(AssetError):
        load_model(path)
    with pytest.raises(AssetError):
        FrameExtractor(b"sai")


@needs_model
def test_timestamps_reset_and_close() -> None:
    pytest.importorskip("mediapipe")
    frame = np.zeros((48, 64, 3), np.uint8)
    with FrameExtractor(load_model(MODEL)) as extractor:
        result = extractor.process(frame, 40)
        assert result.points.shape == (67, 3)
        assert not result.mask.any()
        with pytest.raises(ValueError, match="tăng nghiêm ngặt"):
            extractor.process(frame, 40)
        with pytest.raises(ValueError, match="BGR"):
            extractor.process(np.zeros((48, 64), np.uint8), 80)
        extractor.reset()
        extractor.process(frame, 0)
    with pytest.raises(RuntimeError):
        extractor.process(frame, 80)


@needs_model
def test_real_extraction_of_synthetic_video(tmp_path: Path) -> None:
    pytest.importorskip("mediapipe")
    result = extract_video(make_video(tmp_path / "tiếng việt.mp4"), load_model(MODEL))
    assert len(result.arrays) == 12
    assert np.isnan(result.raw["pose"]).all()


@needs_model
def test_process_started_in_accented_directory(tmp_path: Path) -> None:
    """Thư mục cha của cwd có dấu là điều kiện làm MediaPipe dừng cứng khi nạp model theo đường
    dẫn; nạp bằng bộ đệm phải chạy được mà không đổi cwd của tiến trình."""
    pytest.importorskip("mediapipe")
    cwd = tmp_path / "chuyển đổi ngôn ngữ" / "con"
    cwd.mkdir(parents=True)
    code = (
        "import os, sys, numpy as np\n"
        "from signora.keypoints import FrameExtractor, load_model\n"
        "before = os.getcwd()\n"
        "e = FrameExtractor(load_model(sys.argv[1]))\n"
        "e.process(np.zeros((48, 64, 3), np.uint8), 0); e.reset()\n"
        "e.process(np.zeros((48, 64, 3), np.uint8), 0); e.close()\n"
        "assert os.getcwd() == before\n"
    )
    env = os.environ | {"PYTHONPATH": str(ROOT / "src")}
    done = subprocess.run(
        [sys.executable, "-c", code, str(MODEL)], cwd=cwd, env=env, capture_output=True, timeout=120
    )
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")[-2000:]
