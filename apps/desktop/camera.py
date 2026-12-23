"""Camera: một luồng đọc, một luồng trích keypoint, nối bằng ô chứa frame mới nhất."""

import os
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

from PySide6.QtCore import QObject, QThread, QTimer, Signal

from apps.desktop.backend import KeypointBackend
from apps.desktop.capture import TrackedFrame

MAX_BAD_READS = 30
CONSENT = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\webcam"


class FrameSource(Protocol):
    @property
    def fps(self) -> float: ...

    def read(self) -> Any | None:
        """Frame BGR chưa lật, hoặc None khi đọc hỏng."""
        ...

    def close(self) -> None: ...


class CameraError(Exception):
    pass


class OpenCvCamera:
    def __init__(self, index: int) -> None:
        # Tắt bước biến đổi phần cứng của MSMF: bật thì mở camera mất hàng chục giây.
        os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
        import cv2

        self._capture = cv2.VideoCapture(index, cv2.CAP_MSMF)
        if not self._capture.isOpened():
            self._capture.release()
            raise CameraError("Không mở được camera")
        fps = float(self._capture.get(cv2.CAP_PROP_FPS))
        self._fps = fps if 0 < fps <= 240 else 30.0

    @property
    def fps(self) -> float:
        return self._fps

    def read(self) -> Any | None:
        ok, frame = self._capture.read()
        return frame if ok else None

    def close(self) -> None:
        self._capture.release()


def camera_blocked_by_windows() -> bool:
    """Đọc (không sửa) thiết lập quyền camera của Windows."""
    if sys.platform != "win32":
        return False
    import winreg

    for root, path in (
        (winreg.HKEY_LOCAL_MACHINE, CONSENT),
        (winreg.HKEY_CURRENT_USER, CONSENT),
        (winreg.HKEY_CURRENT_USER, CONSENT + r"\NonPackaged"),
    ):
        try:
            with winreg.OpenKey(root, path) as key:
                if winreg.QueryValueEx(key, "Value")[0] == "Deny":
                    return True
        except OSError:
            continue
    return False


@dataclass(frozen=True, slots=True)
class RawFrame:
    seq: int
    t_ms: int
    image: Any


class LatestFrame:
    """Chỉ giữ frame mới nhất: luồng trích chậm thì frame cũ bị thay, bộ nhớ không tăng."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._frame: RawFrame | None = None
        self._closed = False
        self.dropped = 0

    def put(self, frame: RawFrame) -> None:
        with self._condition:
            if self._frame is not None:
                self.dropped += 1
            self._frame = frame
            self._condition.notify()

    def take(self) -> RawFrame | None:
        """Chờ frame kế tiếp; None khi đã đóng."""
        with self._condition:
            self._condition.wait_for(lambda: self._frame is not None or self._closed)
            frame, self._frame = self._frame, None
            return None if self._closed else frame

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()


class CaptureThread(QThread):
    opened = Signal(float)
    failed = Signal(str)

    def __init__(self, open_source: Callable[[], FrameSource], slot: LatestFrame) -> None:
        super().__init__()
        self._open = open_source
        self._slot = slot
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()
        self._slot.close()

    def run(self) -> None:
        try:
            source = self._open()
        except Exception as error:
            self.failed.emit(str(error))
            return
        try:
            self.opened.emit(source.fps)
            self._read_all(source)
        except Exception as error:
            self.failed.emit(str(error))
        finally:
            source.close()

    def _read_all(self, source: FrameSource) -> None:
        started = time.perf_counter()
        seq, last_t, bad = -1, -1, 0
        while not self._stop.is_set():
            image = source.read()
            t_ms = int((time.perf_counter() - started) * 1000)
            if image is None:
                bad += 1
                if bad >= MAX_BAD_READS:
                    raise CameraError("Camera ngừng gửi hình")
                self._stop.wait(0.02)
                continue
            bad = 0
            seq += 1
            # Hai frame cùng mili giây: bỏ frame sau chứ không bịa timestamp.
            if t_ms > last_t:
                last_t = t_ms
                self._slot.put(RawFrame(seq, t_ms, image))


class TrackThread(QThread):
    tracked = Signal(object)  # TrackedFrame, mọi frame đã trích
    preview = Signal()  # có hình mới trong take_preview(); gộp khi UI chậm
    failed = Signal(str)

    def __init__(self, backend: KeypointBackend, slot: LatestFrame) -> None:
        super().__init__()
        self._backend = backend
        self._slot = slot
        self._lock = threading.Lock()
        self._preview: tuple[Any, TrackedFrame] | None = None

    def take_preview(self) -> tuple[Any, TrackedFrame] | None:
        with self._lock:
            value, self._preview = self._preview, None
            return value

    def run(self) -> None:
        try:
            extractor = self._backend.create()
        except Exception as error:
            self.failed.emit(f"Không nạp được bộ trích keypoint: {error}")
            return
        try:
            while (raw := self._slot.take()) is not None:
                marks = extractor.process(raw.image, raw.t_ms)
                height, width = raw.image.shape[:2]
                frame = TrackedFrame(raw.seq, raw.t_ms, marks.points, marks.mask, width, height)
                self.tracked.emit(frame)
                with self._lock:
                    waiting = self._preview is not None
                    self._preview = (raw.image, frame)
                if not waiting:
                    self.preview.emit()
        except Exception as error:
            self.failed.emit(f"Trích keypoint bị lỗi: {error}")
        finally:
            extractor.close()


class CameraState(StrEnum):
    OFF = "off"
    OPENING = "opening"
    ON = "on"
    ERROR = "error"


class CameraController(QObject):
    """Sống trên luồng UI. Mọi tín hiệu của lượt chạy cũ bị bỏ sau stop()."""

    state_changed = Signal(object)
    tracked = Signal(object)
    preview = Signal(object, object)

    def __init__(
        self,
        backend: KeypointBackend,
        open_source: Callable[[], FrameSource],
        stall_s: float,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._backend = backend
        self._open = open_source
        self.state = CameraState.OFF
        self.problem = ""
        self.blocked = False
        self.fps = 30.0
        self._run: tuple[CaptureThread, TrackThread] | None = None
        self._retired: list[QThread] = []
        self._restart = False
        self._stall_ms = int(stall_s * 1000)
        self._watchdog = QTimer(self, singleShot=True)
        self._watchdog.timeout.connect(lambda: self._fail("Camera không gửi hình"))

    def start(self) -> None:
        if self._run is not None:
            return
        self._set(CameraState.OPENING)
        if self._retired:  # chờ lượt cũ nhả camera rồi mới mở lại
            self._restart = True
            return
        slot = LatestFrame()
        capture, track = CaptureThread(self._open, slot), TrackThread(self._backend, slot)
        self._run = (capture, track)
        capture.opened.connect(self._on_opened)
        capture.failed.connect(self._on_failed)
        track.failed.connect(self._on_failed)
        track.tracked.connect(self._on_tracked)
        track.preview.connect(self._on_preview)
        for thread in self._run:
            thread.finished.connect(self._on_finished)
            thread.start()

    def stop(self) -> None:
        self._restart = False
        self._retire()
        self._set(CameraState.OFF)

    def shutdown(self, timeout_ms: int = 5000) -> bool:
        """True khi mọi luồng đã dừng. Camera treo trong driver thì trả False."""
        self.stop()
        return all([thread.wait(timeout_ms) for thread in list(self._retired)])

    def _retire(self) -> None:
        self._watchdog.stop()
        if self._run is None:
            return
        self._run[0].stop()
        self._retired += self._run
        self._run = None

    def _fail(self, problem: str) -> None:
        self._retire()
        self.problem = problem
        self.blocked = camera_blocked_by_windows()
        self._set(CameraState.ERROR)

    def _set(self, state: CameraState) -> None:
        if state is not self.state or state is CameraState.ERROR:
            self.state = state
            self.state_changed.emit(state)

    def _current(self) -> bool:
        return self._run is not None and self.sender() in self._run

    def _on_opened(self, fps: float) -> None:
        if self._current():
            self.fps = fps
            # Lần nạp MediaPipe đầu tiên có thể mất vài giây nên đợi gấp đôi.
            self._watchdog.start(self._stall_ms * 2)

    def _on_failed(self, problem: str) -> None:
        if self._current():
            self._fail(problem)

    def _on_tracked(self, frame: TrackedFrame) -> None:
        if self._current():
            self._watchdog.start(self._stall_ms)
            self._set(CameraState.ON)
            self.tracked.emit(frame)

    def _on_preview(self) -> None:
        if self._run is not None and self.sender() is self._run[1]:
            value = self._run[1].take_preview()
            if value is not None:
                self.preview.emit(*value)

    def _on_finished(self) -> None:
        thread = self.sender()
        if thread in self._retired:
            thread.wait()  # finished phát ngay trước khi luồng thật sự thoát
            self._retired.remove(thread)
            if not self._retired and self._restart:
                self._restart = False
                self.start()
