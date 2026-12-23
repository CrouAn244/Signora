"""Tăng cường trên chuỗi đã chuẩn hoá, chỉ dùng cho train. Không lật ngang."""

import numpy as np
from numpy.typing import NDArray

from ml.train.config import AugmentConfig
from signora.contracts.codec import LEFT_HAND_SLICE, RIGHT_HAND_SLICE, BoolArray, FloatArray

Batch = tuple[FloatArray, BoolArray, NDArray[np.float32]]


def _retime(
    points: FloatArray,
    mask: BoolArray,
    dt_s: NDArray[np.float32],
    config: AugmentConfig,
    rng: np.random.Generator,
) -> Batch:
    """Cắt nhẹ hai đầu và làm nhanh/chậm cục bộ; điểm nội suy chỉ hợp lệ khi cả hai mẫu có mask."""
    n, frames = points.shape[:2]
    start = config.time_crop * rng.random((n, 1))
    stop = 1 - config.time_crop * rng.random((n, 1))
    u = np.linspace(0, 1, frames)
    # |đạo hàm của phần cong| <= time_warp < 1 nên thời gian luôn tăng
    bend = config.time_warp * (2 * rng.random((n, 1)) - 1)
    warped = u + bend * np.sin(2 * np.pi * u) / (2 * np.pi)
    position = (start + (stop - start) * warped) * (frames - 1)
    low = np.clip(np.floor(position).astype(np.int64), 0, frames - 2)
    part = (position - low).astype(np.float32)[:, :, None]
    rows = np.arange(n)[:, None]
    ok = (mask[rows, low] | (part >= 1)) & (mask[rows, low + 1] | (part <= 0))
    mixed = points[rows, low] * (1 - part[..., None]) + points[rows, low + 1] * part[..., None]
    return np.where(ok[..., None], mixed, 0), ok, (dt_s * (stop - start)[:, 0]).astype(np.float32)


def augment(
    points: FloatArray,
    mask: BoolArray,
    dt_s: NDArray[np.float32],
    config: AugmentConfig,
    rng: np.random.Generator,
) -> Batch:
    points, mask, dt_s = _retime(points, mask, dt_s, config, rng)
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
