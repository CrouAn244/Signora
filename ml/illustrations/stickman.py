"""Vẽ hình người que từ landmark của một frame, cùng khổ và toạ độ với khung gốc (không lật)."""

from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from signora.contracts.codec import NUM_POSE
from signora.keypoints import RawLandmarks, project

Image = NDArray[np.uint8]  # BGR
Color = tuple[int, int, int]


def _loop(*points: int) -> tuple[int, ...]:
    return (*points, points[0])


# Chỉ số theo FaceMesh 478 điểm; test đối chiếu với bảng nối của MediaPipe.
OVAL = _loop(
    *(10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377),
    *(152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109),
)
EYES = (
    _loop(263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466),
    _loop(33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
)
BROWS = (
    (276, 283, 282, 295, 285),
    (300, 293, 334, 296, 336),
    (46, 53, 52, 65, 55),
    (70, 63, 105, 66, 107),
)
LIPS = (
    _loop(
        *(61, 146, 91, 181, 84, 17, 314, 405, 321, 375),
        *(291, 409, 270, 269, 267, 0, 37, 39, 40, 185),
    ),
    _loop(
        *(78, 95, 88, 178, 87, 14, 317, 402, 318, 324),
        *(308, 415, 310, 311, 312, 13, 82, 81, 80, 191),
    ),
)
NOSE = ((168, 6, 197, 195, 5, 4, 1), (98, 97, 2, 326, 327))
IRISES = (468, 473)

# Pose: mắt, tai, mũi, miệng dùng khi không có landmark mặt.
POSE_FACE = ((7, 3, 2, 1, 0, 4, 5, 6, 8), (9, 10))
BODY = ((11, 12), (11, 23), (12, 24), (23, 24))
ARMS = ((11, 13, 15), (12, 14, 16))
FINGERS = ((0, 1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
PALM = _loop(0, 5, 9, 13, 17)

# Tay trái của người ký hiệu xanh, tay phải cam; mỗi ngón một sắc, ngón cái đậm nhất.
LEFT_COLORS: tuple[Color, ...] = (
    (120, 40, 0),
    (190, 70, 0),
    (230, 120, 20),
    (235, 160, 70),
    (225, 190, 120),
)
RIGHT_COLORS: tuple[Color, ...] = (
    (0, 40, 150),
    (0, 80, 215),
    (20, 125, 245),
    (60, 160, 250),
    (110, 190, 250),
)
INK: Color = (60, 60, 60)
FACE_INK: Color = (90, 90, 90)
MOUTH: Color = (70, 30, 170)


def draw_stickman(raw: RawLandmarks, width: int, height: int) -> Image:
    """raw: landmark một frame theo RAW_SHAPES. Điểm thiếu hoặc bị che thì không vẽ."""
    import cv2

    canvas: Image = np.full((height, width, 3), 255, np.uint8)
    size = np.array([width, height])
    points, mask = project(raw)
    pose = [tuple(p) if ok else None for p, ok in zip(_pixels(points, size), mask, strict=True)]
    shoulders = _pixels(points[11:13], size)
    reach = float(np.hypot(*(shoulders[0] - shoulders[1]))) if mask[11:13].all() else height / 3
    thick = max(2, round(reach / 45))
    thin = max(1, thick // 2)

    def line(nodes: list[tuple[int, int] | None], color: Color, width_px: int) -> None:
        for a, b in pairwise(nodes):
            if a is not None and b is not None:
                cv2.line(canvas, a, b, color, width_px, cv2.LINE_AA)

    path: tuple[int, ...]
    for path in BODY + ARMS:
        line([pose[i] for i in path], INK, 2 * thick)
    face = raw["face"]
    if np.isfinite(face).all():
        nodes: list[tuple[int, int] | None] = [tuple(p) for p in _pixels(face, size)]
        for path in (OVAL, *EYES, *NOSE):
            line([nodes[i] for i in path], FACE_INK, thin)
        for path in BROWS:
            line([nodes[i] for i in path], INK, thick)
        for path in LIPS:
            line([nodes[i] for i in path], MOUTH, thin)
        for i in IRISES:
            cv2.circle(canvas, nodes[i], thick, INK, -1, cv2.LINE_AA)
    else:
        for path in POSE_FACE:
            line([pose[i] for i in path], FACE_INK, thick)
    for start, colors in ((NUM_POSE, LEFT_COLORS), (NUM_POSE + 21, RIGHT_COLORS)):
        hand = pose[start : start + 21]
        line([hand[i] for i in PALM], colors[1], thick)
        for path, color in zip(FINGERS, colors, strict=True):
            line([hand[i] for i in path], color, thick)
            tip = hand[path[-1]]
            if tip is not None:
                cv2.circle(canvas, tip, thick, color, -1, cv2.LINE_AA)
    return canvas


def _pixels(points: NDArray[np.float32], size: NDArray[np.int64]) -> NDArray[np.int64]:
    # Toạ độ có thể nằm ngoài ảnh; giới hạn để cv2 không tràn số, đoạn thẳng vẫn được cắt đúng.
    return np.rint(np.clip(points[:, :2], -4, 5) * size).astype(np.int64)
