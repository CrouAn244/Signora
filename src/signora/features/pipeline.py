"""Chuẩn hoá theo vai, nội suy theo thời gian có mask, kênh cho mạng và đặc trưng cho SVM.

Mọi hàm nhận mảng có thể kèm chiều batch phía trước để train và suy luận dùng đúng một đường.
"""

from dataclasses import asdict, dataclass, fields
from typing import Any, Literal, Self

import numpy as np
from numpy.typing import NDArray

from signora.contracts.codec import (
    LEFT_HAND_SLICE,
    NUM_POINTS,
    NUM_POSE,
    RIGHT_HAND_SLICE,
    BoolArray,
    FloatArray,
)
from signora.contracts.sequence import KeypointArrays
from signora.features.graph import (
    LEFT_ELBOW,
    LEFT_HAND_ROOT,
    LEFT_SHOULDER,
    LEFT_WRIST,
    LOCAL_REFERENCE,
    RIGHT_ELBOW,
    RIGHT_HAND_ROOT,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from signora.segmentation.motion import MotionMeter

FEATURE_VERSION = "feat-2"
SVM_FRAMES = 32
NETWORK_FRAMES = 64
_COORD_LIMIT = 10.0  # |toạ độ tỷ lệ ảnh| lớn hơn mức này là vô lý, coi như mất điểm
_SVM_BINS = 8

InvalidCode = Literal["too_short", "too_long", "no_shoulders", "no_hands"]
_MESSAGES: dict[InvalidCode, str] = {
    "too_short": "Đoạn quá ngắn để nhận diện",
    "too_long": "Đoạn quá dài, hãy tách thành từng ký hiệu",
    "no_shoulders": "Không thấy đủ hai vai",
    "no_hands": "Không thấy đủ bàn tay trong đoạn",
}


class InvalidSequence(ValueError):
    """Chuỗi không đủ điều kiện nhận diện; code để đếm, thông báo để hiển thị."""

    def __init__(self, code: InvalidCode) -> None:
        super().__init__(_MESSAGES[code])
        self.code: InvalidCode = code


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    frames: int = NETWORK_FRAMES
    use_z: bool = False  # z của pose và tay khác gốc, nhiễu; mặc định bỏ
    min_frames: int = 6
    min_duration_ms: int = 250
    max_duration_ms: int = 20_000  # clip dài nhất của kho VieSign là 17,48 s
    max_gap_ms: int = 400  # không nội suy qua khoảng mất điểm dài hơn
    min_shoulder_ratio: float = 0.02  # vai trùng: bề rộng/cạnh ảnh dài nhất
    min_shoulder_fraction: float = 0.2
    min_hand_frames: int = 5
    # Cắt tay nghỉ ở hai đầu. Lý lẽ vật lý, không dò trên dữ liệu; đơn vị bề rộng vai (~0,4 m)/giây.
    motion_start_speed: float = 0.6  # ~0,24 m/s, nhanh hơn trôi tay và rung landmark lúc nghỉ
    motion_stop_speed: float = 0.3  # chuyển động đã có thì kéo dài tới khi chậm hơn mức này
    min_motion_ms: int = 150  # landmark giật một frame chỉ hiện trong cửa sổ đo 100 ms
    hold_ms: int = 200  # phần tay còn giơ nhưng yên được giữ: thế tay cuối mang nghĩa

    def __post_init__(self) -> None:
        if self.frames < _SVM_BINS or self.frames % _SVM_BINS:
            raise ValueError(f"frames phải là bội dương của {_SVM_BINS}")

    def to_json(self) -> dict[str, int | float | str | bool | None]:
        return {
            "feature.version": FEATURE_VERSION,
            **{f"feature.{k}": v for k, v in asdict(self).items()},
        }

    @classmethod
    def from_json(cls, config: dict[str, Any]) -> Self:
        values = {
            k.removeprefix("feature."): v for k, v in config.items() if k.startswith("feature.")
        }
        version = values.pop("version", None)
        if version != FEATURE_VERSION:
            raise ValueError(f"feature.version={version} không được hỗ trợ")
        if set(values) != {f.name for f in fields(cls)}:
            raise ValueError("cấu hình đặc trưng thiếu hoặc thừa trường")
        return cls(**values)


@dataclass(frozen=True, slots=True)
class Prepared:
    """Chuỗi đã chuẩn hoá và lấy mẫu lại. Điểm mask False có toạ độ 0."""

    points: FloatArray  # [F, 67, 3], đơn vị bề rộng vai, gốc giữa hai vai
    mask: BoolArray  # [F, 67]
    dt_s: float  # khoảng cách hai mẫu liên tiếp


def _shoulder_frame(
    pixels: NDArray[np.float64], mask: BoolArray, limit_px: float, min_fraction: float
) -> tuple[NDArray[np.float64], float]:
    """Tâm vai theo frame (nội suy qua frame mất vai) và bề rộng vai trung vị của cả clip."""
    left, right = pixels[:, LEFT_SHOULDER], pixels[:, RIGHT_SHOULDER]
    width = np.hypot(*(left - right)[:, :2].T)
    valid = mask[:, LEFT_SHOULDER] & mask[:, RIGHT_SHOULDER] & (width > limit_px)
    if not valid.any() or valid.mean() < min_fraction:
        raise InvalidSequence("no_shoulders")
    index = np.arange(len(pixels))
    middle = (left + right) / 2
    center = np.stack([np.interp(index, index[valid], middle[valid, a]) for a in range(3)], axis=1)
    return center, float(np.median(width[valid]))


def _resample(
    points: NDArray[np.float64],
    mask: BoolArray,
    t_ms: NDArray[np.float64],
    target: NDArray[np.float64],
    max_gap_ms: int,
) -> tuple[FloatArray, BoolArray]:
    out = np.zeros((len(target), NUM_POINTS, 3), dtype=np.float32)
    out_mask = np.zeros((len(target), NUM_POINTS), dtype=np.bool_)
    for v in np.flatnonzero(mask.any(axis=0)):
        times = t_ms[mask[:, v]]
        after = np.searchsorted(times, target, side="left")
        inside = after < len(times)
        after_c = np.minimum(after, len(times) - 1)
        exact = inside & (times[after_c] == target)
        gap = times[after_c] - times[np.maximum(after_c - 1, 0)]
        valid = exact | (inside & (after > 0) & (gap <= max_gap_ms))
        for axis in range(3):
            values = np.interp(target, times, points[mask[:, v], v, axis])
            out[valid, v, axis] = values[valid]
        out_mask[:, v] = valid
    return out, out_mask


def _without_rest(
    sequence: KeypointArrays, mask: BoolArray, hands: NDArray[np.intp], config: FeatureConfig
) -> NDArray[np.intp]:
    """Chỉ số frame có tay sau khi bỏ tay nghỉ ở hai đầu; không cắt gì ở giữa.

    Tay hạ bị bỏ hết, tay giơ yên giữ lại hold_ms. Ký hiệu tĩnh, hoặc phần còn lại quá ngắn để
    nhận diện, thì trả nguyên hands: bước này không được tạo thêm lý do từ chối.
    """
    t_ms = sequence.t_ms
    meter = MotionMeter(sequence.width, sequence.height, config.max_gap_ms)
    motion = [
        meter.update(sequence.points[i], mask[i], int(t_ms[i])) for i in range(int(hands[-1]) + 1)
    ]
    speed = np.array([m.speed for m in motion])
    speed[: hands[0]] = 0
    edges = np.flatnonzero(np.diff(speed >= config.motion_stop_speed, prepend=False, append=False))
    runs = [
        (first, last)
        for first, last in zip(edges[::2], edges[1::2] - 1, strict=True)
        if speed[first : last + 1].max() >= config.motion_start_speed
        and t_ms[last] - t_ms[first] >= config.min_motion_ms
    ]
    if not runs or t_ms[runs[-1][1]] - t_ms[runs[0][0]] < config.min_duration_ms:
        return hands
    begin, end = runs[0][0], runs[-1][1]
    lowered = np.flatnonzero([m.lowered for m in motion])
    keep = (t_ms[hands] >= t_ms[begin] - config.hold_ms) & (
        t_ms[hands] <= t_ms[end] + config.hold_ms
    )
    keep &= hands > max(lowered[lowered < begin], default=-1)
    keep &= hands < min(lowered[lowered > end], default=len(t_ms))
    kept: NDArray[np.intp] = hands[keep]
    if (
        len(kept) < config.min_hand_frames
        or t_ms[kept[-1]] - t_ms[kept[0]] < config.min_duration_ms
    ):
        return hands
    return kept


def prepare(sequence: KeypointArrays, config: FeatureConfig) -> Prepared:
    """Raise InvalidSequence khi chuỗi không dùng được; không cắt bớt clip dài.

    Phần đầu/cuối không thấy tay hoặc tay nghỉ bị bỏ để clip kho dữ liệu, đoạn "Một từ" (ghi từ
    Bắt đầu tới Kết thúc) và đoạn live đã phân đoạn cùng quy ước.
    """
    t_ms = sequence.t_ms.astype(np.float64)
    if len(t_ms) < config.min_frames or t_ms[-1] - t_ms[0] < config.min_duration_ms:
        raise InvalidSequence("too_short")
    if t_ms[-1] - t_ms[0] > config.max_duration_ms:
        raise InvalidSequence("too_long")

    raw = sequence.points.astype(np.float64)
    mask = sequence.mask & (np.abs(raw) <= _COORD_LIMIT).all(axis=2)
    pixels = raw * np.array([sequence.width, sequence.height, sequence.width], dtype=np.float64)
    limit_px = config.min_shoulder_ratio * max(sequence.width, sequence.height)
    center, scale = _shoulder_frame(pixels, mask, limit_px, config.min_shoulder_fraction)

    hands = np.flatnonzero(mask[:, NUM_POSE:].any(axis=1))
    if len(hands) < config.min_hand_frames:
        raise InvalidSequence("no_hands")
    if t_ms[hands[-1]] - t_ms[hands[0]] < config.min_duration_ms:
        raise InvalidSequence("no_hands")
    hands = _without_rest(sequence, mask, hands, config)
    keep = slice(int(hands[0]), int(hands[-1]) + 1)
    span_ms = t_ms[hands[-1]] - t_ms[hands[0]]

    points = pixels.copy()
    points[:, :, :2] -= center[:, None, :2]
    points[:, :NUM_POSE, 2] -= center[:, None, 2]  # z của tay đã tính từ cổ tay
    points /= scale
    target = np.linspace(t_ms[hands[0]], t_ms[hands[-1]], config.frames)
    out, out_mask = _resample(points[keep], mask[keep], t_ms[keep], target, config.max_gap_ms)
    if not config.use_z:
        out[:, :, 2] = 0
    return Prepared(out, out_mask, float(span_ms / 1000 / (config.frames - 1)))


def channel_count(config: FeatureConfig) -> int:
    return (3 if config.use_z else 2) * 3 + 1


def network_channels(
    points: FloatArray, mask: BoolArray, dt_s: float | NDArray[Any], config: FeatureConfig
) -> FloatArray:
    """[..., F, V, 3] -> [..., C, F, V]: vị trí, vận tốc (vai/giây), vị trí cục bộ, mask."""
    xyz = points[..., : 3 if config.use_z else 2]
    velocity = np.zeros_like(xyz)
    moved = mask[..., 1:, :] & mask[..., :-1, :]
    step = np.asarray(dt_s, dtype=np.float32)[..., None, None, None]
    velocity[..., 1:, :, :] = np.where(
        moved[..., None], (xyz[..., 1:, :, :] - xyz[..., :-1, :, :]) / step, 0
    )
    both = mask & mask[..., LOCAL_REFERENCE]
    local = np.where(both[..., None], xyz - xyz[..., LOCAL_REFERENCE, :], 0)
    stacked = np.concatenate(
        [xyz, velocity, local, mask[..., None].astype(np.float32)], axis=-1
    ).astype(np.float32)
    result: FloatArray = np.moveaxis(stacked, -1, -3)
    return result


def svm_features(prepared: Prepared) -> FloatArray:
    """Vector cố định: trung bình theo 8 đoạn thời gian + độ lệch chuẩn, min, max từng kênh.

    Kênh mỗi frame: vị trí khuỷu/cổ tay (8), vận tốc cổ tay (4), hình hai bàn tay tương đối
    cổ tay chia cỡ bàn tay (80). Kèm tỷ lệ thấy mỗi bàn tay theo đoạn và thời lượng.
    """
    points, mask = prepared.points[..., :2].astype(np.float64), prepared.mask
    values: list[NDArray[np.float64]] = []
    valid: list[BoolArray] = []

    arms = [LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST]
    values.append(points[:, arms].reshape(len(points), -1))
    valid.append(np.repeat(mask[:, arms], 2, axis=1))

    wrists = [LEFT_WRIST, RIGHT_WRIST]
    speed = np.zeros((len(points), 2, 2))
    speed[1:] = np.diff(points[:, wrists], axis=0) / prepared.dt_s
    moved = np.zeros((len(points), 2), dtype=np.bool_)
    moved[1:] = mask[1:, wrists] & mask[:-1, wrists]
    values.append(speed.reshape(len(points), -1))
    valid.append(np.repeat(moved, 2, axis=1))

    for root, part in ((LEFT_HAND_ROOT, LEFT_HAND_SLICE), (RIGHT_HAND_ROOT, RIGHT_HAND_SLICE)):
        shape = points[:, part] - points[:, root, None]
        seen = mask[:, part] & mask[:, root, None]
        size = np.where(seen, np.hypot(shape[..., 0], shape[..., 1]), 0).max(axis=1)
        shape = shape[:, 1:] / np.maximum(size, 1e-6)[:, None, None]
        values.append(shape.reshape(len(points), -1))
        valid.append(np.repeat(seen[:, 1:] & (size > 1e-6)[:, None], 2, axis=1))

    x = np.concatenate(values, axis=1)
    ok = np.concatenate(valid, axis=1)
    x = np.where(ok, x, 0)
    bins_x = x.reshape(_SVM_BINS, -1, x.shape[1])
    bins_ok = ok.reshape(_SVM_BINS, -1, x.shape[1])
    bin_mean = bins_x.sum(axis=1) / np.maximum(bins_ok.sum(axis=1), 1)
    count = np.maximum(ok.sum(axis=0), 1)
    mean = x.sum(axis=0) / count
    std = np.sqrt((np.where(ok, x - mean, 0) ** 2).sum(axis=0) / count)
    seen_any = ok.any(axis=0)
    low = np.where(seen_any, np.where(ok, x, np.inf).min(axis=0, initial=np.inf), 0)
    high = np.where(seen_any, np.where(ok, x, -np.inf).max(axis=0, initial=-np.inf), 0)
    presence = np.stack([mask[:, LEFT_HAND_ROOT], mask[:, RIGHT_HAND_ROOT]], axis=1)
    presence_bins = presence.reshape(_SVM_BINS, -1, 2).mean(axis=1)
    duration = prepared.dt_s * (len(points) - 1)
    result: FloatArray = np.concatenate(
        [bin_mean.ravel(), std, low, high, presence_bins.ravel(), [duration]]
    ).astype(np.float32)
    return result
