"""Đổi toạ độ keypoint (tỷ lệ ảnh, chưa lật) sang toạ độ khung preview có letterbox và lật gương."""

from dataclasses import dataclass

from signora.contracts.codec import LEFT_HAND_SLICE, NUM_POSE, RIGHT_HAND_SLICE

_HAND = (
    *((0, 1), (1, 2), (2, 3), (3, 4)),
    *((0, 5), (5, 6), (6, 7), (7, 8)),
    *((5, 9), (9, 10), (10, 11), (11, 12)),
    *((9, 13), (13, 14), (14, 15), (15, 16)),
    *((13, 17), (0, 17), (17, 18), (18, 19), (19, 20)),
)
# Thân trên: vai, khuỷu, cổ tay, hông (chỉ số pose MediaPipe).
POSE_EDGES = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24))
LEFT_EDGES = tuple((LEFT_HAND_SLICE.start + a, LEFT_HAND_SLICE.start + b) for a, b in _HAND)
RIGHT_EDGES = tuple((RIGHT_HAND_SLICE.start + a, RIGHT_HAND_SLICE.start + b) for a, b in _HAND)
assert LEFT_HAND_SLICE.start == NUM_POSE


@dataclass(frozen=True, slots=True)
class Letterbox:
    """Ảnh được thu phóng giữ tỷ lệ và canh giữa trong khung."""

    left: float
    top: float
    width: float
    height: float

    @classmethod
    def fit(cls, image_w: int, image_h: int, view_w: float, view_h: float) -> "Letterbox":
        scale = min(view_w / image_w, view_h / image_h)
        width, height = image_w * scale, image_h * scale
        return cls((view_w - width) / 2, (view_h - height) / 2, width, height)

    def map(self, x: float, y: float, *, mirrored: bool) -> tuple[float, float]:
        return (
            self.left + (1 - x if mirrored else x) * self.width,
            self.top + y * self.height,
        )
