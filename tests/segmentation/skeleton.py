"""Khung xương tổng hợp: điều khiển vị trí cổ tay phải/trái theo thời gian (đơn vị bề rộng vai)."""

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from signora.contracts.codec import NUM_HAND, NUM_POINTS
from signora.contracts.sequence import KeypointArrays

WIDTH, HEIGHT = 1280, 720
SHOULDER_PX = 200.0
CENTRE = np.array([640.0, 220.0])
DOWN = np.array([-0.8, 1.9])
UP = np.array([-0.6, 0.6])

Path = Callable[[float], NDArray[np.float64]]


def arrays(
    right: Sequence[NDArray[np.float64]] | NDArray[np.float64],
    t_ms: Sequence[int] | NDArray[np.int64],
    *,
    noise: float = 0.0,
    size: tuple[int, int] = (WIDTH, HEIGHT),
    shoulder_px: float = SHOULDER_PX,
) -> KeypointArrays:
    """Tay phải theo quỹ đạo cho trước, tay trái luôn hạ; đủ vai và hông."""
    frames = len(t_ms)
    points = np.zeros((frames, NUM_POINTS, 3))
    mask = np.zeros((frames, NUM_POINTS), dtype=np.bool_)
    rng = np.random.default_rng(0)

    def put(index: int, position: NDArray[np.float64]) -> None:
        pixels = CENTRE + shoulder_px * position
        points[:, index, :2] = pixels / np.array(size)
        mask[:, index] = True

    put(11, np.array([0.5, 0.0]))
    put(12, np.array([-0.5, 0.0]))
    put(23, np.array([0.35, 1.7]))
    put(24, np.array([-0.35, 1.7]))
    left = -DOWN * np.array([1, -1])
    for wrist, start, path in ((15, 25, left), (16, 46, np.asarray(right))):
        put(wrist, path)
        for joint in range(NUM_HAND):
            put(start + joint, path + np.array([0.02 * (joint % 4), -0.05 * (joint // 4)]))
    points[..., :2] += rng.normal(0, noise, points[..., :2].shape) * shoulder_px / np.array(size)
    points[~mask] = 0
    return KeypointArrays(
        points.astype(np.float32), mask, np.asarray(t_ms, dtype=np.int64), size[0], size[1]
    )


class Script:
    """Ghép các pha: move (đi tới đích), wave (ký hiệu), hold (giữ yên)."""

    def __init__(self, fps: float = 30.0, start: NDArray[np.float64] = DOWN) -> None:
        self.step = 1000 / fps
        self.positions: list[NDArray[np.float64]] = [np.array(start, dtype=float)]

    @property
    def now(self) -> int:
        return round((len(self.positions) - 1) * self.step)

    def _run(self, ms: float, path: Path) -> "Script":
        count = max(1, round(ms / self.step))
        self.positions += [path((i + 1) / count) for i in range(count)]
        return self

    def hold(self, ms: float) -> "Script":
        here = self.positions[-1]
        return self._run(ms, lambda _: here)

    def move(self, target: NDArray[np.float64], ms: float) -> "Script":
        here = self.positions[-1]
        return self._run(ms, lambda u: here + (target - here) * u)

    def wave(self, ms: float, size: float = 0.4) -> "Script":
        """Vòng tròn quanh một điểm: tốc độ đều, 1 vòng mỗi 600 ms."""
        here = self.positions[-1]
        turns = max(1, round(ms / 600))

        def path(u: float) -> NDArray[np.float64]:
            angle = 2 * np.pi * turns * u
            return here + size * np.array([np.sin(angle), 1 - np.cos(angle)])

        return self._run(ms, path)

    def sign(self, ms: float = 900) -> "Script":
        return self.move(UP, 300).wave(ms).move(DOWN, 300)

    def times(self) -> NDArray[np.int64]:
        return np.round(np.arange(len(self.positions)) * self.step).astype(np.int64)

    def build(self, noise: float = 0.0) -> KeypointArrays:
        return arrays(np.stack(self.positions), self.times(), noise=noise)
