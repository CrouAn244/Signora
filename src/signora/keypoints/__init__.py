"""Trích keypoint MediaPipe dùng chung cho app, batch và train; chiếu về 67 điểm kp-v1.

cv2 và mediapipe chỉ được nạp khi tạo FrameExtractor hoặc gọi extract_video.
"""

from signora.keypoints.cache import (
    CACHE_SCHEMA,
    CachedClip,
    CacheError,
    cache_key,
    read_cache,
    read_cache_meta,
    write_cache,
)
from signora.keypoints.extractor import ASSET_SHA256, AssetError, FrameExtractor, load_model
from signora.keypoints.landmarks import (
    EXTRACTOR_VERSION,
    POSE_VISIBILITY_MIN,
    RAW_SHAPES,
    FrameLandmarks,
    RawLandmarks,
    project,
)
from signora.keypoints.video import (
    ExtractedVideo,
    ExtractionCancelledError,
    VideoError,
    extract_video,
)

__all__ = [
    "ASSET_SHA256",
    "CACHE_SCHEMA",
    "EXTRACTOR_VERSION",
    "POSE_VISIBILITY_MIN",
    "RAW_SHAPES",
    "AssetError",
    "CacheError",
    "CachedClip",
    "ExtractedVideo",
    "ExtractionCancelledError",
    "FrameExtractor",
    "FrameLandmarks",
    "RawLandmarks",
    "VideoError",
    "cache_key",
    "extract_video",
    "load_model",
    "project",
    "read_cache",
    "read_cache_meta",
    "write_cache",
]
