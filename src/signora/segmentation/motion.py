"""Tốc độ tay theo thời gian, đơn vị bề rộng vai/giây. Chỉ nhìn về quá khứ."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from signora.contracts.codec import BoolArray, FloatArray

LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
HIPS = np.array([23, 24])
# Mỗi tay: cổ tay theo pose, cổ tay theo bàn tay, rồi năm đầu ngón.
HANDS = (
    np.array([15, 25, 29, 33, 37, 41, 45]),
    np.array([16, 46, 50, 54, 58, 62, 66]),
)
WRISTS = 2

# Đo dịch chuyển trên một đoạn ngắn thay vì hai frame kề nhau, để rung landmark không thành tốc độ.
WINDOW_MS = 100
SCALE_FRAMES = 15
# Không thấy hông thì cổ tay thấp hơn vai chừng này lần bề rộng vai là đã hạ.
LOWERED_SHOULDERS = 1.6

_Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Motion:
    speed: float  # tay nhanh nhất trong các tay đo được
    certain: bool  # False: có tay vừa mất dấu hoặc chưa đủ frame, speed có thể thấp hơn thật
    lowered: bool  # mọi tay đều hạ hoặc chưa từng thấy


class MotionMeter:
    """Tay hạ và tay mất dấu (che, ra khung) quá max_gap_ms được coi là đứng yên."""

    def __init__(self, width: int, height: int, max_gap_ms: int) -> None:
        self._size = np.array([width, height], dtype=np.float64)
        self._max_gap_ms = max_gap_ms
        self._widths: deque[float] = deque(maxlen=SCALE_FRAMES)
        self._shoulder_y = 0.0
        self._window: deque[tuple[int, _Array, BoolArray]] = deque()
        self._seen_ms: list[int | None] = [None, None]
        self._down = [True, True]

    def update(self, points: FloatArray, mask: BoolArray, t_ms: int) -> Motion:
        xy = points[:, :2] * self._size
        if mask[LEFT_SHOULDER] and mask[RIGHT_SHOULDER]:
            width = float(np.hypot(*(xy[LEFT_SHOULDER] - xy[RIGHT_SHOULDER])))
            if width > 0:
                self._widths.append(width)
                self._shoulder_y = float(xy[LEFT_SHOULDER, 1] + xy[RIGHT_SHOULDER, 1]) / 2
        while len(self._window) > 1 and self._window[0][0] < t_ms - WINDOW_MS:
            self._window.popleft()
        scale = float(np.median(self._widths)) if self._widths else None
        speeds = [self._hand_speed(hand, xy, mask, t_ms, scale) for hand in (0, 1)]
        self._window.append((t_ms, xy, mask.copy()))
        known = [speed for speed in speeds if speed is not None]
        return Motion(max(known, default=0.0), len(known) == len(speeds), all(self._down))

    def _hand_speed(
        self, hand: int, xy: _Array, mask: BoolArray, t_ms: int, scale: float | None
    ) -> float | None:
        index = HANDS[hand]
        wrists = index[:WRISTS][mask[index[:WRISTS]]]
        if len(wrists) == 0:
            seen = self._seen_ms[hand]
            lost = seen is None or t_ms - seen > self._max_gap_ms
            return 0.0 if lost or self._down[hand] else None
        self._seen_ms[hand] = t_ms
        wrist = xy[wrists[0]]
        self._down[hand] = self._is_down(wrist, xy, mask, scale)
        if self._down[hand]:
            return 0.0
        if scale is None:
            return None

        speed = None
        for group in (index[:WRISTS], index[WRISTS:]):
            # Mốc so sánh là frame cũ nhất trong cửa sổ còn thấy cùng điểm.
            for before_ms, before_xy, before_mask in self._window:
                both = group[mask[group] & before_mask[group]]
                if len(both):
                    moved = np.hypot(*(xy[both] - before_xy[both]).T).mean()
                    value = float(moved) / scale / (t_ms - before_ms) * 1000
                    speed = value if speed is None else max(speed, value)
                    break
        return speed

    def _is_down(self, wrist: _Array, xy: _Array, mask: BoolArray, scale: float | None) -> bool:
        hips = HIPS[mask[HIPS]]
        if len(hips):
            return bool(wrist[1] >= xy[hips, 1].mean())
        return scale is not None and bool(wrist[1] >= self._shoulder_y + LOWERED_SHOULDERS * scale)
