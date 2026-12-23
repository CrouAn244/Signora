"""Đầu ra landmark đầy đủ của HolisticLandmarker và phép chiếu về 67 điểm kp-v1."""

from dataclasses import dataclass

import numpy as np

from signora.contracts.codec import NUM_HAND, NUM_POSE, POSE_SLICE, BoolArray, FloatArray

# Đổi cấu hình MediaPipe hoặc quy tắc trong project() thì phải tăng số cuối.
EXTRACTOR_VERSION = "mediapipe-1.2.3-holistic-video-1"

# Ngưỡng quy ước của MediaPipe (drawing_utils), không chọn từ dữ liệu dự án.
POSE_VISIBILITY_MIN = 0.5

# Bộ phận không phát hiện được thì cả khối là NaN.
RAW_SHAPES: dict[str, tuple[int, ...]] = {
    "pose": (33, 3),
    "pose_visibility": (33,),
    "pose_presence": (33,),
    "pose_world": (33, 3),
    "left_hand": (NUM_HAND, 3),
    "right_hand": (NUM_HAND, 3),
    "left_hand_world": (NUM_HAND, 3),
    "right_hand_world": (NUM_HAND, 3),
    "face": (478, 3),
}

RawLandmarks = dict[str, FloatArray]


@dataclass(frozen=True, slots=True)
class FrameLandmarks:
    points: FloatArray  # [67, 3]
    mask: BoolArray  # [67]
    raw: RawLandmarks  # theo RAW_SHAPES


def project(raw: RawLandmarks) -> tuple[FloatArray, BoolArray]:
    """Chiếu một frame hoặc cả chuỗi [T, ...] về (points, mask) kp-v1.

    Điểm tay: mask True khi MediaPipe trả tay đó. Điểm pose: MediaPipe luôn ngoại suy đủ 33 điểm,
    kể cả điểm bị che hay ngoài khung, nên chỉ nhận điểm có visibility >= POSE_VISIBILITY_MIN.
    Toạ độ ngoài [0, 1] được giữ nguyên. Điểm mask False có giá trị 0.
    """
    points = np.concatenate(
        [raw["pose"][..., :NUM_POSE, :], raw["left_hand"], raw["right_hand"]], axis=-2
    ).astype(np.float32)
    mask: BoolArray = np.isfinite(points).all(axis=-1)
    mask[..., POSE_SLICE] &= raw["pose_visibility"][..., :NUM_POSE] >= POSE_VISIBILITY_MIN
    points[~mask] = 0.0
    return points, mask
