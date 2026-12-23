"""Tăng cường trên chuỗi đã chuẩn hoá, chỉ dùng cho train. Không lật ngang."""

import numpy as np
from numpy.typing import NDArray

from ml.train.config import AugmentConfig
from signora.contracts.codec import (
    LEFT_HAND_SLICE,
    RIGHT_HAND_SLICE,
    BoolArray,
    FloatArray,
    IntArray,
)
from signora.features.graph import LEFT_ELBOW, LEFT_HAND_ROOT, RIGHT_ELBOW, RIGHT_HAND_ROOT

Batch = tuple[FloatArray, BoolArray, NDArray[np.float32]]

# Tay nghỉ đặt trước bụng: khoảng cách tới giữa hai vai, đơn vị bề rộng vai; và thời gian đưa tay.
REST_X, REST_Y, MOVE_S = (0.1, 0.4), (1.0, 1.5), (0.2, 0.45)
# Mỗi tay: cổ tay của bàn tay, khuỷu, các điểm đi theo cổ tay (pose và bàn tay), phía của nó.
ARMS = (
    (LEFT_HAND_ROOT, LEFT_ELBOW, np.r_[15:23:2, LEFT_HAND_SLICE], 1),
    (RIGHT_HAND_ROOT, RIGHT_ELBOW, np.r_[16:23:2, RIGHT_HAND_SLICE], -1),
)


def _step(dt_s: NDArray[np.float32], config: AugmentConfig, rng: np.random.Generator) -> IntArray:
    """[N] số mẫu giữa hai frame giả lập; 1 là giữ nguyên. Không thưa hơn min_fps."""
    widest = np.maximum(np.floor(1 / (config.min_fps * dt_s)), 1)
    step = 1 + np.floor(rng.random(len(dt_s)) * widest)
    slow = rng.random(len(dt_s)) < config.low_fps_probability
    return np.where(slow, step, 1).astype(np.int64)


def _retime(
    points: FloatArray,
    mask: BoolArray,
    dt_s: NDArray[np.float32],
    config: AugmentConfig,
    rng: np.random.Generator,
) -> tuple[FloatArray, BoolArray, NDArray[np.float32], NDArray[np.float64]]:
    """Cắt nhẹ hai đầu, nhanh/chậm cục bộ, giảm fps và kéo dài hai đầu bằng thế tay đứng yên.

    Điểm nội suy chỉ hợp lệ khi cả hai mẫu có mask. Trả kèm số giây trước và sau ký hiệu, [2, N, F].
    """
    n, frames = points.shape[:2]
    start = config.time_crop * rng.random((n, 1))
    stop = 1 - config.time_crop * rng.random((n, 1))
    signed_s = dt_s[:, None] * (frames - 1) * (stop - start)
    rest_s = config.rest_max_s * rng.random((n, 2)) * (rng.random((n, 2)) < config.rest_probability)
    total_s = signed_s + rest_s.sum(axis=1, keepdims=True)
    clock = np.linspace(0, 1, frames) * total_s - rest_s[:, :1]
    u = np.clip(clock / signed_s, 0, 1)
    outside_s = np.stack([-clock, clock - signed_s]).clip(min=0)
    # |đạo hàm của phần cong| <= time_warp < 1 nên thời gian luôn tăng
    bend = config.time_warp * (2 * rng.random((n, 1)) - 1)
    warped = u + bend * np.sin(2 * np.pi * u) / (2 * np.pi)
    position = (start + (stop - start) * warped) * (frames - 1)
    step = _step(dt_s, config, rng)[:, None]
    low = np.clip((position // step).astype(np.int64) * step, 0, frames - 2)
    high = np.minimum(low + step, frames - 1)
    part = ((position - low) / (high - low)).astype(np.float32)[:, :, None]
    rows = np.arange(n)[:, None]
    ok = (mask[rows, low] | (part >= 1)) & (mask[rows, high] | (part <= 0))
    mixed = points[rows, low] * (1 - part[..., None]) + points[rows, high] * part[..., None]
    dt_new = (total_s[:, 0] / (frames - 1)).astype(np.float32)
    return np.where(ok[..., None], mixed, 0), ok, dt_new, outside_s


def _move_to_rest(
    points: FloatArray, mask: BoolArray, outside_s: NDArray[np.float64], rng: np.random.Generator
) -> None:
    """Sửa tại chỗ phần chèn thêm: nửa số clip giữ thế tay, nửa còn lại đưa tay thấy được về nghỉ.

    outside_s [2, N, F]: số giây trước và sau ký hiệu, 0 khi đang trong ký hiệu.
    """
    n = len(points)
    down = rng.random(n) < 0.5
    move_s = rng.uniform(*MOVE_S, (n, 1))
    ramp = np.where(down[:, None], np.clip(outside_s / move_s, 0, 1), 0).astype(np.float32)
    x, y = rng.uniform(*REST_X, n), rng.uniform(*REST_Y, n)
    for root, elbow, parts, side in ARMS:
        target = np.stack([side * x, y], axis=1).astype(np.float32)
        for amount, edge in zip(ramp, (0, -1), strict=True):
            # Phần chèn thêm là thế tay đứng yên nên frame mép của mảng chính là thế tay đó.
            away = (target - points[:, edge, root, :2]) * mask[:, edge, root, None]
            shift = amount[:, :, None] * away[:, None]
            points[:, :, parts, :2] += shift[:, :, None]
            points[:, :, elbow, :2] += shift / 2


def augment(
    points: FloatArray,
    mask: BoolArray,
    dt_s: NDArray[np.float32],
    config: AugmentConfig,
    rng: np.random.Generator,
) -> Batch:
    points, mask, dt_s, outside_s = _retime(points, mask, dt_s, config, rng)
    _move_to_rest(points, mask, outside_s, rng)
    n, frames = points.shape[:2]
    angle = np.deg2rad(rng.uniform(-config.rotate_deg, config.rotate_deg, n))
    scale = rng.uniform(1 - config.scale, 1 + config.scale, (n, 2))
    cos, sin = np.cos(angle), np.sin(angle)
    # định thức luôn dương: không bao giờ thành ảnh gương
    linear = np.stack([np.stack([cos, -sin], 1), np.stack([sin, cos], 1)], 1) * scale[:, None]
    shift = rng.uniform(-config.shift, config.shift, (n, 1, 1, 2))
    points = points.copy()
    points[..., :2] = np.einsum("nij,nfvj->nfvi", linear, points[..., :2]) + shift
    points[..., :2] += rng.normal(0, config.noise, points[..., :2].shape)

    mask = mask.copy()
    for i in np.flatnonzero(rng.random(n) < config.hand_drop_probability):
        hand = LEFT_HAND_SLICE if rng.random() < 0.5 else RIGHT_HAND_SLICE
        length = int(rng.uniform(0, config.hand_drop_length) * frames)
        first = int(rng.integers(0, frames - length + 1))
        mask[i, first : first + length, hand] = False
    points[~mask] = 0
    return points.astype(np.float32), mask, dt_s
