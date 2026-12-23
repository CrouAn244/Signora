"""Trích keypoint từ tệp video trên luồng riêng: có tiến độ, huỷ, chặn sớm video quá dài."""

import threading
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from apps.desktop.backend import KeypointBackend
from signora.contracts.sequence import MAX_REST_FRAMES, KeypointSequence, encode_frames

TOO_LONG = (
    f"Video dài hơn {MAX_REST_FRAMES} khung hình (khoảng 30 giây). "
    "Hãy chọn video chỉ có một ký hiệu; app không tự cắt bớt."
)


class FileThread(QThread):
    progress = Signal(int, int)  # đã xong, tổng ước lượng (0 nếu không biết)
    extracted = Signal(object)  # KeypointSequence
    failed = Signal(str)

    def __init__(self, backend: KeypointBackend, path: Path) -> None:
        super().__init__()
        self._backend = backend
        self._path = path
        self._cancel = threading.Event()
        self._too_long = False

    def cancel(self) -> None:
        self._cancel.set()

    def _on_progress(self, done: int, total: int | None) -> None:
        self._too_long = done > MAX_REST_FRAMES
        self.progress.emit(done, total or 0)

    def run(self) -> None:
        try:
            video = self._backend.extract_video(
                self._path,
                progress=self._on_progress,
                cancelled=lambda: self._cancel.is_set() or self._too_long,
            )
            if self._too_long or len(video.arrays) > MAX_REST_FRAMES:
                raise ValueError(TOO_LONG)
            sequence = KeypointSequence(
                extractor_version=self._backend.extractor_version,
                fps_nominal=video.fps_nominal,
                width=video.arrays.width,
                height=video.arrays.height,
                frames=encode_frames(video.arrays),
            )
        except Exception as error:
            if not self._cancel.is_set():
                self.failed.emit(TOO_LONG if self._too_long else f"Không đọc được video: {error}")
        else:
            if not self._cancel.is_set():
                self.extracted.emit(sequence)
