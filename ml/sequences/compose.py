"""Ghép keypoint của từng clip thành một chuỗi liên tục kèm mốc bắt đầu/kết thúc từng từ."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ml.data.viesign import DataError
from ml.sequences.manifest import Item, SequenceSpec
from signora.contracts.codec import NUM_POINTS
from signora.contracts.sequence import KeypointArrays
from signora.segmentation import MotionMeter

# Mọi clip được đưa về cùng khung và cùng cỡ người, vì kho có nhiều độ phân giải.
WIDTH, HEIGHT = 1280, 720
SHOULDER_PX = 200.0
CENTRE = np.array([640.0, 220.0])
STEP_MS = 33
TRANSITION_MS = 200  # cuối mỗi khoảng nghỉ, tay di chuyển tới tư thế đầu của clip sau
JITTER = 0.003  # rung landmark khi đứng yên, theo bề rộng vai
ARMS = slice(13, NUM_POINTS)  # khuỷu tay trở đi, gồm hai bàn tay
# Mốc tham chiếu: phần clip có tốc độ tay trên 15% mức cao của chính clip đó. Quy tắc cố định,
# nhìn cả clip, không dùng SegmentationConfig đang được chấm.
ACTIVE_FRACTION = 0.15

Loader = Callable[[Item], KeypointArrays]
_Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Word:
    start_ms: int
    end_ms: int
    label_id: int | None = None  # None với bản tự quay, không có nhãn ký hiệu


@dataclass(frozen=True, slots=True)
class Example:
    example_id: str
    arrays: KeypointArrays
    words: tuple[Word, ...]


@dataclass(slots=True)
class _Clip:
    points: _Array  # pixel trên khung chung
    mask: NDArray[np.bool_]
    t_ms: NDArray[np.int64]  # từ 0


def active_range(arrays: KeypointArrays) -> tuple[int, int]:
    """Chỉ số frame đầu và cuối có chuyển động của một clip một từ."""
    meter = MotionMeter(arrays.width, arrays.height, max_gap_ms=400)
    speed = np.array(
        [
            meter.update(arrays.points[i], arrays.mask[i], int(arrays.t_ms[i])).speed
            for i in range(len(arrays))
        ]
    )
    peak = float(np.percentile(speed, 95)) if len(speed) else 0.0
    if peak <= 0:
        raise DataError("clip không có chuyển động tay đo được")
    moving = np.flatnonzero(speed >= ACTIVE_FRACTION * peak)
    return int(moving[0]), int(moving[-1])


def _to_canvas(arrays: KeypointArrays) -> _Clip:
    both = arrays.mask[:, 11] & arrays.mask[:, 12]
    if not both.any():
        raise DataError("clip không thấy hai vai")
    source = np.array([arrays.width, arrays.height, arrays.width], dtype=np.float64)
    pixels = arrays.points * source
    left, right = pixels[both, 11, :2], pixels[both, 12, :2]
    width = float(np.median(np.hypot(*(left - right).T)))
    if width <= 0:
        raise DataError("hai vai trùng nhau")
    points = pixels * (SHOULDER_PX / width)
    centre = np.median((left + right) / 2, axis=0) * (SHOULDER_PX / width)
    points[..., :2] += CENTRE - centre
    return _Clip(points, arrays.mask.copy(), arrays.t_ms - arrays.t_ms[0])


def _still(point: _Array, mask: NDArray[np.bool_], ms: int, rng: np.random.Generator) -> _Clip:
    frames = max(0, round(ms / STEP_MS))
    points = np.repeat(point[None], frames, axis=0)
    points[..., :2] += rng.normal(0, JITTER * SHOULDER_PX, points[..., :2].shape)
    return _Clip(points, np.repeat(mask[None], frames, axis=0), np.arange(frames) * STEP_MS)


def _bridge(before: _Clip, after: _Clip, ms: int, rng: np.random.Generator) -> _Clip:
    pause = _still(before.points[-1], before.mask[-1], ms, rng)
    moving = min(len(pause.t_ms), round(TRANSITION_MS / STEP_MS))
    if moving:
        weight = (np.arange(1, moving + 1) / (moving + 1))[:, None, None]
        pause.points[-moving:] += weight * (after.points[0] - before.points[-1])
        pause.mask[-moving:] &= after.mask[0]
    return pause


def _inject(clip: _Clip, item: Item, start: int, stop: int, rng: np.random.Generator) -> _Clip:
    """Chèn đoạn giữ tĩnh ở giữa và che tay ở 1/4 phần chuyển động."""
    if item.dropout_ms:
        begin = clip.t_ms[start] + (clip.t_ms[stop] - clip.t_ms[start]) // 4
        hidden = (clip.t_ms >= begin) & (clip.t_ms < begin + item.dropout_ms)
        clip.mask[np.flatnonzero(hidden), ARMS] = False
    if item.hold_ms:
        middle = (start + stop) // 2
        still = _still(clip.points[middle], clip.mask[middle], item.hold_ms, rng)
        length = len(still.t_ms) * STEP_MS
        cut = middle + 1
        clip.points = np.concatenate([clip.points[:cut], still.points, clip.points[cut:]])
        clip.mask = np.concatenate([clip.mask[:cut], still.mask, clip.mask[cut:]])
        clip.t_ms = np.concatenate(
            [clip.t_ms[:cut], clip.t_ms[middle] + STEP_MS + still.t_ms, clip.t_ms[cut:] + length]
        )
    return clip


def compose(spec: SequenceSpec, load: Loader) -> Example:
    rng = np.random.default_rng([spec.seed, int.from_bytes(spec.sequence_id.encode()[-8:])])
    clips: list[_Clip] = []
    ranges: list[tuple[int, int]] = []  # ms trong clip, đã tính đoạn giữ tĩnh chèn thêm
    for item in spec.items:
        arrays = load(item)
        start, stop = active_range(arrays)
        clip = _to_canvas(arrays)
        frames_after = len(clip.t_ms) - stop
        clip = _inject(clip, item, start, stop, rng)
        ranges.append((int(clip.t_ms[start]), int(clip.t_ms[len(clip.t_ms) - frames_after])))
        clips.append(clip)

    first, last = clips[0], clips[-1]
    parts = [_still(first.points[0], first.mask[0], spec.pauses_ms[0], rng), first]
    for index, clip in enumerate(clips[1:], start=1):
        parts += [_bridge(clips[index - 1], clip, spec.pauses_ms[index], rng), clip]
    parts.append(_still(last.points[-1], last.mask[-1], spec.pauses_ms[-1], rng))

    offset, times, words = 0, [], []
    for index, part in enumerate(parts):
        if len(part.t_ms) == 0:
            continue
        times.append(part.t_ms + offset)
        if index % 2:
            start_ms, stop_ms = ranges[index // 2]
            label = spec.items[index // 2].label_id
            words.append(Word(offset + start_ms, offset + stop_ms, label))
        offset += int(part.t_ms[-1]) + STEP_MS
    mask = np.concatenate([part.mask for part in parts])
    points = np.concatenate([part.points for part in parts]) / np.array([WIDTH, HEIGHT, WIDTH])
    points[~mask] = 0
    arrays = KeypointArrays(
        points.astype(np.float32), mask, np.concatenate(times).astype(np.int64), WIDTH, HEIGHT
    )
    return Example(spec.sequence_id, arrays, tuple(words))
