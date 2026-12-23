"""Chọn 3-5 mốc minh hoạ của một clip từ chuỗi keypoint.

Mốc tốt là lúc tay dừng hoặc đổi hướng, khi mọi tay đang dùng đều thấy rõ. Các hằng số là quy ước
để có ảnh dễ nhìn, không khớp từ dữ liệu; người duyệt vẫn là người quyết định cuối.
"""

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from signora.contracts.codec import LEFT_HAND_SLICE, RIGHT_HAND_SLICE, BoolArray
from signora.contracts.sequence import KeypointArrays
from signora.segmentation.motion import HIPS, LEFT_SHOULDER, LOWERED_SHOULDERS, RIGHT_SHOULDER

MIN_STEPS, MAX_STEPS = 3, 5
MIN_GAP_MS, MAX_GAP_MS = 120.0, 400.0
SPEED_MS = 60  # đo dịch chuyển trong ±60 ms
TURN_MS = 120  # so hướng đi 120 ms trước và sau
LOST_MS = 300  # tay khuất ngắn hơn chừng này vẫn đang tham gia ký hiệu
STILL_SPEED = 0.5  # bề rộng vai/giây; đỉnh tốc độ thấp hơn là clip tĩnh
MIN_TRAVEL = 0.05  # bề rộng vai; ngắn hơn thì hướng đi chỉ là rung
MIN_SCORE = 0.5

_HANDS = (LEFT_HAND_SLICE, RIGHT_HAND_SLICE)
_TIPS = np.array([0, 4, 8, 12, 16, 20])
_Float = NDArray[np.float64]


class StepError(ValueError):
    """Clip không chọn được mốc. `code`: no_body, hands_lost, too_short, bad_steps."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class StepPlan:
    frames: tuple[int, ...]  # chỉ số frame, tăng dần
    static: bool  # không thấy chuyển động rõ: người duyệt phải xem kỹ
    usable: BoolArray  # frame có mọi tay đang dùng đều thấy rõ
    clear_rate: float  # tỉ lệ frame usable từ lúc đưa tay lên tới lúc hạ tay
    hand_px: float  # trung vị khoảng cách cổ tay - gốc ngón giữa, pixel


def _closed(active: BoolArray, t_ms: NDArray[np.int64]) -> BoolArray:
    """Lấp các khoảng mất tay ngắn hơn LOST_MS nằm giữa hai lần thấy tay."""
    result = active.copy()
    seen = np.flatnonzero(active)
    for before, after in itertools.pairwise(seen):
        if t_ms[after] - t_ms[before] <= LOST_MS:
            result[before:after] = True
    return result


def plan_steps(clip: KeypointArrays) -> StepPlan:
    t_ms = clip.t_ms
    xy: _Float = clip.points[..., :2].astype(np.float64) * (clip.width, clip.height)
    body = clip.mask[:, LEFT_SHOULDER] & clip.mask[:, RIGHT_SHOULDER]
    if not body.any():
        raise StepError("no_body", "không thấy hai vai")
    shoulders = xy[body][:, [LEFT_SHOULDER, RIGHT_SHOULDER]]
    scale = float(np.median(np.hypot(*(shoulders[:, 0] - shoulders[:, 1]).T)))
    if scale <= 0:
        raise StepError("no_body", "hai vai trùng nhau")
    hips = clip.mask[:, HIPS].all(axis=1)
    lowered_y = (
        float(np.median(xy[hips][:, HIPS, 1]))
        if hips.any()
        else float(np.median(shoulders[..., 1])) + LOWERED_SHOULDERS * scale
    )

    seen = np.stack([clip.mask[:, hand].all(axis=1) for hand in _HANDS])
    raised = seen & np.stack([xy[:, hand.start, 1] < lowered_y for hand in _HANDS])
    active = raised if raised.any() else seen  # ký hiệu làm thấp hơn hông thì nhận mọi frame
    if not active.any():
        raise StepError("hands_lost", "không thấy tay ở frame nào")
    in_use = np.stack([_closed(row, t_ms) for row in active])
    usable: BoolArray = active.any(axis=0) & (active | ~in_use).all(axis=0)
    where = np.flatnonzero(usable)
    first, last = np.flatnonzero(active.any(axis=0))[[0, -1]]
    clear_rate = len(where) / (last - first + 1)
    span = float(t_ms[where[-1]] - t_ms[where[0]]) if len(where) else 0.0
    if span < 2 * MIN_GAP_MS:
        raise StepError("too_short", "đoạn thấy rõ tay quá ngắn")
    gap = float(np.clip(span / 6, MIN_GAP_MS, MAX_GAP_MS))

    tips = np.stack([xy[:, hand][:, _TIPS] for hand in _HANDS]) / scale  # [tay, T, điểm, 2]
    tips = _bridge(tips, active, in_use, t_ms)
    speed = _speed(tips, in_use, t_ms)
    peak = float(np.nanmax(speed[usable])) if np.isfinite(speed[usable]).any() else 0.0
    static = peak < STILL_SPEED
    chosen: list[int] = []
    if not static:
        score = 1 - np.nan_to_num(speed, nan=peak) / peak + _turn(tips, in_use, t_ms)
        chosen = _peaks(_smooth(score, t_ms), where, t_ms, gap)
    _fill(chosen, where, _progress(speed, where, t_ms, static), t_ms, gap)
    if len(chosen) < MIN_STEPS:
        raise StepError("hands_lost", "các frame thấy rõ tay quá rời rạc")

    palms = [
        np.hypot(*(xy[active[i], hand.start] - xy[active[i], hand.start + 9]).T)
        for i, hand in enumerate(_HANDS)
    ]
    return StepPlan(
        tuple(sorted(chosen)), static, usable, clear_rate, float(np.median(np.concatenate(palms)))
    )


def _bridge(tips: _Float, active: BoolArray, in_use: BoolArray, t_ms: NDArray[np.int64]) -> _Float:
    """Nội suy qua chỗ mất tay ngắn, chỉ để đo tốc độ và hướng; frame đó vẫn không được chọn."""
    result = tips.copy()
    for hand in range(len(tips)):
        gap, known = in_use[hand] & ~active[hand], active[hand]
        for point, axis in np.ndindex(tips.shape[2:]):
            track = tips[hand, :, point, axis]
            result[hand, gap, point, axis] = np.interp(t_ms[gap], t_ms[known], track[known])
    return result


def _speed(tips: _Float, active: BoolArray, t_ms: NDArray[np.int64]) -> _Float:
    """Tay nhanh nhất, bề rộng vai/giây; NaN khi không đo được tay nào."""
    before = np.searchsorted(t_ms, t_ms - SPEED_MS)
    after = np.searchsorted(t_ms, t_ms + SPEED_MS, side="right") - 1
    elapsed = np.maximum(t_ms[after] - t_ms[before], 1) / 1000
    moved = np.hypot(*np.moveaxis(tips[:, after] - tips[:, before], -1, 0)).mean(axis=-1)
    known = active[:, after] & active[:, before] & (after > before)
    speed = np.where(known, moved / elapsed, -1.0).max(axis=0)
    return np.where(speed < 0, np.nan, speed)


def _turn(tips: _Float, active: BoolArray, t_ms: NDArray[np.int64]) -> _Float:
    """0 khi đi thẳng, 1 khi quay ngược hướng; lấy tay đổi hướng mạnh nhất."""
    before = np.searchsorted(t_ms, t_ms - TURN_MS)
    after = np.searchsorted(t_ms, t_ms + TURN_MS, side="right") - 1
    centre = tips.mean(axis=2)
    come, go = centre - centre[:, before], centre[:, after] - centre
    lengths = np.hypot(*np.moveaxis(come, -1, 0)), np.hypot(*np.moveaxis(go, -1, 0))
    known = active & active[:, before] & active[:, after] & (np.minimum(*lengths) > MIN_TRAVEL)
    cosine = (come * go).sum(axis=-1) / np.maximum(lengths[0] * lengths[1], 1e-9)
    return np.where(known, (1 - cosine) / 2, 0.0).max(axis=0)


def _smooth(score: _Float, t_ms: NDArray[np.int64]) -> _Float:
    """Trung bình ±80 ms, để giữa một lần dừng cao điểm hơn hai mép."""
    total = np.concatenate([[0.0], np.cumsum(score)])
    before = np.searchsorted(t_ms, t_ms - 80)
    after = np.searchsorted(t_ms, t_ms + 80, side="right")
    return np.asarray((total[after] - total[before]) / (after - before))


def _peaks(
    score: _Float, where: NDArray[np.intp], t_ms: NDArray[np.int64], gap: float
) -> list[int]:
    chosen: list[int] = []
    for i in sorted(where, key=lambda i: (-score[i], i)):
        near = where[np.abs(t_ms[where] - t_ms[i]) <= gap / 2]
        if score[i] < MIN_SCORE or len(chosen) == MAX_STEPS:
            break
        if score[i] >= score[near].max() and _far(chosen, int(i), t_ms, gap):
            chosen.append(int(i))
    return chosen


def _progress(
    speed: _Float, where: NDArray[np.intp], t_ms: NDArray[np.int64], static: bool
) -> _Float:
    """Tiến độ 0..1 của ký hiệu: nửa theo thời gian, nửa theo quãng đường tay đã đi."""
    clock = (t_ms - t_ms[where[0]]) / (t_ms[where[-1]] - t_ms[where[0]])
    if static:
        return np.asarray(clock)
    path = np.cumsum(np.nan_to_num(speed) * np.diff(t_ms, prepend=t_ms[0]))
    length = path[where[-1]] - path[where[0]]
    if length <= 0:
        return np.asarray(clock)
    return np.asarray((clock + (path - path[where[0]]) / length) / 2)


def _fill(
    chosen: list[int],
    where: NDArray[np.intp],
    progress: _Float,
    t_ms: NDArray[np.int64],
    gap: float,
) -> None:
    """Thêm mốc vào chỗ trống rộng nhất cho đủ MIN_STEPS (chuyển động đều hoặc clip tĩnh)."""
    while len(chosen) < MIN_STEPS:
        free = [int(i) for i in where if _far(chosen, int(i), t_ms, gap)]
        if not free:
            return

        def room(i: int) -> float:
            edges = 2 * min(progress[i], 1 - progress[i])
            return float(min([edges, *(abs(progress[i] - progress[j]) for j in chosen)]))

        chosen.append(max(free, key=lambda i: (room(i), -i)))


def _far(chosen: list[int], i: int, t_ms: NDArray[np.int64], gap: float) -> bool:
    return all(abs(int(t_ms[i]) - int(t_ms[j])) >= gap for j in chosen)


def check_frames(frames: Sequence[int], clip: KeypointArrays) -> tuple[int, ...]:
    """Điều kiện cho cả mốc tự chọn lẫn đặt tay: 3-5 mốc, đúng thứ tự, đủ thưa, thấy tay."""
    if not MIN_STEPS <= len(frames) <= MAX_STEPS:
        raise StepError("bad_steps", f"cần {MIN_STEPS}-{MAX_STEPS} mốc")
    if not all(0 <= i < len(clip) for i in frames):
        raise StepError("bad_steps", "mốc nằm ngoài clip")
    if any(clip.t_ms[b] - clip.t_ms[a] < MIN_GAP_MS for a, b in itertools.pairwise(frames)):
        raise StepError("bad_steps", "mốc sai thứ tự hoặc sát nhau quá")
    if not all(any(clip.mask[i, hand].all() for hand in _HANDS) for i in frames):
        raise StepError("bad_steps", "có mốc không thấy tay nào")
    return tuple(frames)
