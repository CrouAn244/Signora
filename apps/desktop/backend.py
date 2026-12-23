"""Bộ trích keypoint app dùng, ở dạng Protocol để test chạy được không cần MediaPipe."""

from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol, cast

from apps.desktop.config import ensure_ascii_cwd, model_path
from signora.contracts.codec import BoolArray, FloatArray
from signora.contracts.sequence import KeypointArrays


class Landmarks(Protocol):
    @property
    def points(self) -> FloatArray: ...

    @property
    def mask(self) -> BoolArray: ...


class Extractor(Protocol):
    def process(self, frame_bgr: Any, t_ms: int) -> Landmarks: ...

    def close(self) -> None: ...


class ExtractedVideo(Protocol):
    @property
    def arrays(self) -> KeypointArrays: ...

    @property
    def fps_nominal(self) -> float: ...


class KeypointBackend(Protocol):
    @property
    def extractor_version(self) -> str: ...

    def create(self) -> Extractor:
        """Gọi trên luồng sẽ dùng extractor."""
        ...

    def extract_video(
        self,
        path: Path,
        *,
        progress: Callable[[int, int | None], None],
        cancelled: Callable[[], bool],
    ) -> ExtractedVideo: ...


class MediaPipeBackend:
    """Nối tới signora.keypoints. Model chỉ đọc và kiểm hash một lần."""

    def __init__(self, model: Path | None = None) -> None:
        self._keypoints: Any = import_module("signora.keypoints")
        self._path = (model or model_path()).resolve()
        self._model: bytes | None = None

    @property
    def extractor_version(self) -> str:
        return cast(str, self._keypoints.EXTRACTOR_VERSION)

    def _bytes(self) -> bytes:
        ensure_ascii_cwd()
        if self._model is None:
            self._model = cast(bytes, self._keypoints.load_model(self._path))
        return self._model

    def create(self) -> Extractor:
        return cast(Extractor, self._keypoints.FrameExtractor(self._bytes()))

    def extract_video(
        self,
        path: Path,
        *,
        progress: Callable[[int, int | None], None],
        cancelled: Callable[[], bool],
    ) -> ExtractedVideo:
        return cast(
            ExtractedVideo,
            self._keypoints.extract_video(
                path.resolve(), self._bytes(), progress=progress, cancelled=cancelled
            ),
        )
