"""Phân đoạn theo khoảng nghỉ, dùng chung cho offline và live."""

from signora.segmentation.motion import Motion, MotionMeter
from signora.segmentation.segmenter import PauseSegmenter

__all__ = ["Motion", "MotionMeter", "PauseSegmenter"]
