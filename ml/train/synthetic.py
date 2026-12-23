"""Chuỗi keypoint tổng hợp: mỗi lớp là một quỹ đạo tay và một hình bàn tay riêng.

Chỉ để kiểm mã, không mô phỏng ký hiệu thật; số đo trên dữ liệu này không phải kết quả.
"""

import numpy as np
from numpy.typing import NDArray

from signora.contracts.codec import LEFT_HAND_SLICE, NUM_HAND, NUM_POINTS, NUM_POSE
from signora.contracts.codec import RIGHT_HAND_SLICE as RIGHT
from signora.contracts.sequence import KeypointArrays

WIDTH, HEIGHT = 640, 480
FPS = 30

# Vị trí pose (đơn vị bề rộng vai, gốc giữa hai vai, y hướng xuống) lúc đứng yên.
_POSE = np.zeros((NUM_POSE, 2))
_POSE[:11] = [[0.1 * np.cos(i), -0.8 + 0.05 * np.sin(i)] for i in range(11)]
_POSE[11], _POSE[12] = (0.5, 0.0), (-0.5, 0.0)
_POSE[23], _POSE[24] = (0.35, 1.6), (-0.35, 1.6)


def _hand_shape(rng: np.random.Generator) -> NDArray[np.float64]:
    """21 điểm: cổ tay ở gốc, mỗi ngón một độ dài và hướng riêng theo lớp."""
    shape = np.zeros((NUM_HAND, 2))
    length = rng.uniform(0.15, 0.6, 5)
    angle = np.linspace(-0.6, 0.6, 5) + rng.uniform(-0.25, 0.25, 5)
    for finger in range(5):
        for joint in range(4):
            reach = length[finger] * (joint + 1) / 4
            shape[1 + 4 * finger + joint] = reach * np.array(
                [np.sin(angle[finger]), -np.cos(angle[finger])]
            )
    return shape


def make_sequence(
    label_id: int, rng: np.random.Generator, *, noise: float = 0.02, world_seed: int = 0
) -> KeypointArrays:
    """Một lần thực hiện lớp label_id: khác cỡ người, vị trí đứng, tốc độ, nhiễu, mất điểm."""
    style = np.random.default_rng([world_seed, label_id])
    two_handed = bool(style.random() < 0.5)
    shapes = (_hand_shape(style), _hand_shape(style))
    start, end = style.uniform([-0.6, -0.6], [0.6, 0.9], (2, 2))
    swing, cycles = style.uniform(-0.5, 0.5, 2), int(style.integers(0, 4))

    frames = int(rng.integers(35, 80))
    t_ms = np.cumsum(rng.integers(30, 37, frames)).astype(np.int64)
    phase = np.linspace(0, 1, frames)[:, None]
    path = start + (end - start) * phase + swing * np.sin(np.pi * cycles * phase)
    wrists = {
        "right": path + rng.normal(0, 0.04, 2),
        "left": path * [-1, 1] if two_handed else np.tile([0.7, 1.5], (frames, 1)),
    }

    body = np.zeros((frames, NUM_POINTS, 2))
    body[:, :NUM_POSE] = _POSE
    for side, shoulder, elbow, wrist, part, shape in (
        ("left", 11, 13, 15, LEFT_HAND_SLICE, shapes[1]),
        ("right", 12, 14, 16, RIGHT, shapes[0]),
    ):
        position = wrists[side]
        body[:, wrist] = position
        body[:, elbow] = (position + _POSE[shoulder]) / 2 + [0, 0.3]
        body[:, [wrist + 2, wrist + 4, wrist + 6]] = position[:, None]
        body[:, part] = position[:, None] + shape
    body += rng.normal(0, noise, body.shape)

    scale = rng.uniform(90, 140)
    center = np.array([WIDTH / 2, HEIGHT * 0.45]) + rng.uniform(-30, 30, 2)
    points = np.zeros((frames, NUM_POINTS, 3), dtype=np.float32)
    points[:, :, :2] = (body * scale + center) / [WIDTH, HEIGHT]
    mask = np.ones((frames, NUM_POINTS), dtype=np.bool_)
    mask[rng.random(frames) < 0.05, RIGHT] = False
    if not two_handed:
        mask[:, LEFT_HAND_SLICE] = False
    points[~mask] = 0
    return KeypointArrays(points, mask, t_ms, WIDTH, HEIGHT)


def make_dataset(
    classes: int, per_class: int, seed: int, *, noise: float = 0.02
) -> tuple[list[KeypointArrays], NDArray[np.int64]]:
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(classes, dtype=np.int64), per_class)
    return [make_sequence(int(label), rng, noise=noise) for label in labels], labels
