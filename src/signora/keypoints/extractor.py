"""Bọc MediaPipe HolisticLandmarker chế độ VIDEO: một frame chưa lật vào, landmark ra."""

import hashlib
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

from signora.contracts.codec import FloatArray
from signora.keypoints.landmarks import RAW_SHAPES, FrameLandmarks, RawLandmarks, project

ASSET_SHA256 = "e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8"


class AssetError(ValueError):
    """Tệp model không đúng asset đã khoá."""


def _check_model(data: bytes) -> bytes:
    digest = hashlib.sha256(data).hexdigest()
    if digest != ASSET_SHA256:
        raise AssetError(f"model holistic sai sha256: {digest}")
    return data


def load_model(path: str | Path) -> bytes:
    return _check_model(Path(path).read_bytes())


def _block(landmarks: Any, name: str) -> FloatArray:
    shape = RAW_SHAPES[name]
    if not landmarks:
        return np.full(shape, np.nan, dtype=np.float32)
    array = np.array([(p.x, p.y, p.z) for p in landmarks], dtype=np.float32)
    if array.shape != shape:
        raise RuntimeError(f"{name}: MediaPipe trả {array.shape}, cần {shape}")
    return array


def _scores(landmarks: Any, attribute: str) -> FloatArray:
    if not landmarks:
        return np.full(RAW_SHAPES["pose_visibility"], np.nan, dtype=np.float32)
    # None (extractor không cho điểm tin cậy) thành NaN.
    return np.array([getattr(p, attribute) for p in landmarks], dtype=np.float32)


def raw_from_result(result: Any) -> RawLandmarks:
    return {
        "pose": _block(result.pose_landmarks, "pose"),
        "pose_visibility": _scores(result.pose_landmarks, "visibility"),
        "pose_presence": _scores(result.pose_landmarks, "presence"),
        "pose_world": _block(result.pose_world_landmarks, "pose_world"),
        "left_hand": _block(result.left_hand_landmarks, "left_hand"),
        "right_hand": _block(result.right_hand_landmarks, "right_hand"),
        "left_hand_world": _block(result.left_hand_world_landmarks, "left_hand_world"),
        "right_hand_world": _block(result.right_hand_world_landmarks, "right_hand_world"),
        "face": _block(result.face_landmarks, "face"),
    }


class FrameExtractor:
    """Dùng trên một luồng tại một thời điểm.

    Không cần đổi cwd: MediaPipe chỉ dừng cứng ở thư mục có dấu khi nạp model bằng
    `model_asset_path`; nạp bằng bộ đệm thì không đi qua bước tìm tệp đó.
    """

    def __init__(self, model_bytes: bytes) -> None:
        self._model = _check_model(model_bytes)
        self._last_t_ms = -1
        self._landmarker: Any = None
        self._closed = False
        self._open()

    def _open(self) -> None:
        import mediapipe as mp

        vision = mp.tasks.vision
        self._landmarker = vision.HolisticLandmarker.create_from_options(
            vision.HolisticLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_buffer=self._model),
                running_mode=vision.RunningMode.VIDEO,
            )
        )

    def process(self, frame_bgr: NDArray[np.uint8], t_ms: int) -> FrameLandmarks:
        """t_ms phải tăng nghiêm ngặt kể từ lần reset gần nhất."""
        import cv2
        import mediapipe as mp

        if self._closed:
            raise RuntimeError("FrameExtractor đã đóng")
        if frame_bgr.dtype != np.uint8 or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame phải là uint8 [H, W, 3] BGR")
        if t_ms <= self._last_t_ms:
            raise ValueError(f"t_ms phải tăng nghiêm ngặt: {t_ms} sau {self._last_t_ms}")
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        raw = raw_from_result(self._landmarker.detect_for_video(image, int(t_ms)))
        self._last_t_ms = int(t_ms)
        points, mask = project(raw)
        return FrameLandmarks(points, mask, raw)

    def reset(self) -> None:
        """Bỏ toàn bộ trạng thái tracking và làm mượt; gọi giữa hai clip hoặc hai phiên camera."""
        if self._closed:
            raise RuntimeError("FrameExtractor đã đóng")
        if self._last_t_ms < 0:
            return
        self._landmarker.close()
        self._open()
        self._last_t_ms = -1

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._landmarker.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
