"""Keypoint tổng hợp cho test desktop."""

import time
from collections.abc import Callable

import numpy as np

from signora.contracts.codec import NUM_POINTS
from signora.contracts.sequence import Frame, KeypointArrays, encode_frames


def arrays(count: int, step_ms: int = 33) -> KeypointArrays:
    rng = np.random.default_rng(7)
    return KeypointArrays(
        rng.random((count, NUM_POINTS, 3), dtype=np.float32),
        rng.random((count, NUM_POINTS)) > 0.2,
        np.arange(count, dtype=np.int64) * step_ms,
        640,
        480,
    )


def frames(count: int, first: int = 0) -> list[Frame]:
    return encode_frames(arrays(first + count))[first:]


def wait_for(condition: Callable[[], object], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "quá hạn chờ"
        time.sleep(0.01)
