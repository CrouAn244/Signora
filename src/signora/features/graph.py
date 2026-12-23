"""Cây và đồ thị cạnh công bố của 67 điểm kp-v1 (dùng cho kênh cục bộ và ST-GCN)."""

import numpy as np

from signora.contracts.codec import NUM_HAND, NUM_POINTS, NUM_POSE, FloatArray, IntArray

LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16  # cổ tay của pose
LEFT_HAND_ROOT = NUM_POSE  # cổ tay của tay trái
RIGHT_HAND_ROOT = NUM_POSE + NUM_HAND

# Cha của từng điểm pose; mũi (0) là gốc, vai nối mũi thay cho cổ (MediaPipe không có điểm cổ).
_POSE_PARENT = (
    0,
    0,
    1,
    2,
    0,
    4,
    5,
    3,
    6,
    0,
    0,
    0,
    0,
    11,
    12,
    13,
    14,
    15,
    16,
    15,
    16,
    15,
    16,
    11,
    12,
)
# Mỗi ngón là một chuỗi xuất phát từ cổ tay.
_HAND_PARENT = (0, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19)


def _parents() -> IntArray:
    left = [NUM_POSE + p for p in _HAND_PARENT]
    right = [RIGHT_HAND_ROOT + p for p in _HAND_PARENT]
    left[0], right[0] = LEFT_WRIST, RIGHT_WRIST
    return np.array([*_POSE_PARENT, *left, *right], dtype=np.int64)


PARENT: IntArray = _parents()
# Cạnh ngoài cây: hai vai, hai hông.
EXTRA_EDGES = ((LEFT_SHOULDER, RIGHT_SHOULDER), (23, 24))

# Mốc của kênh cục bộ: điểm bàn tay lấy cổ tay của chính tay đó, điểm pose lấy cha.
LOCAL_REFERENCE: IntArray = PARENT.copy()
LOCAL_REFERENCE[LEFT_HAND_ROOT:RIGHT_HAND_ROOT] = LEFT_HAND_ROOT
LOCAL_REFERENCE[RIGHT_HAND_ROOT:] = RIGHT_HAND_ROOT


def adjacency() -> FloatArray:
    """[3, V, V]: tự nối, hướng về gốc, hướng ra ngoài; chuẩn hoá theo bậc của nút nhận."""
    inward = np.zeros((NUM_POINTS, NUM_POINTS), dtype=np.float32)
    for child, parent in enumerate(PARENT):
        if child != parent:
            inward[parent, child] = 1
    for a, b in EXTRA_EDGES:
        inward[a, b] = inward[b, a] = 1
    stack = np.stack([np.eye(NUM_POINTS, dtype=np.float32), inward, inward.T])
    degree = stack.sum(axis=2, keepdims=True)
    result: FloatArray = (stack / np.maximum(degree, 1)).astype(np.float32)
    return result
