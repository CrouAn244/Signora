"""Đo độ trễ từ lúc nghỉ tay tới lúc thẻ hiện, trên chính app, API và segmenter thật (SN-028).

python -m scripts.measure_latency --bundle <thư mục bundle> [--count 100] [--video tệp | --camera 0]

Mở cửa sổ app thật, đưa frame vào đúng chỗ của camera, chạy tab Chuỗi ký hiệu (WS) rồi tab Một từ
(REST), mỗi lúc một lượt. Không có --video/--camera thì phát clip hình que tổng hợp. Mặc định là
lượt chạy thử; --official chỉ nhận mã đã commit, bundle thật, nguồn thật và ít nhất 100 lượt.
Cách đọc kết quả và lệnh đo thật: docs/ops/do-tre.md. Chỉ ghi số tổng hợp, không ghi keypoint, tên
clip, nhãn. Mã thoát: 0 đủ lượt, 1 thiếu lượt, 2 sai tham số.
"""

import argparse
import json
import multiprocessing
import os
import platform
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch
from urllib.parse import urlsplit

import numpy as np

from signora.bundle import BundleError, bundle_digest, load_bundle
from signora.contracts.bundle import BundleManifest
from signora.contracts.results import SegmentResult, SegmentStatus
from signora.contracts.sequence import KeypointArrays

if TYPE_CHECKING:
    from apps.desktop.backend import ExtractedVideo, Extractor, KeypointBackend, Landmarks
    from apps.desktop.camera import FrameSource
    from apps.desktop.main_window import MainWindow

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = Path("D:/signora-derived/latency")
MIN_OFFICIAL = 100
SIGN_FRAMES = 30  # một vòng vẫy tay của chuỗi tổng hợp
REST_MARGIN_MS = 500  # nghỉ dài hơn min_pause_ms chừng này để mỗi ký hiệu thành một đoạn
WORD_TURN_S = 1.2  # thời gian ghi mỗi lượt ở tab Một từ
MAX_ERRORS = 10  # nhiều lỗi hơn thì dừng, không đo tiếp trên API hỏng
SENTENCE = 6  # xoá chuỗi thẻ sau chừng này từ, như khi người dùng xong một câu
DOCKER: tuple[str, ...] = ("docker",)  # test thay bằng bản giả
CODE_PATHS = ("src", "ml", "configs", "apps", "services", "scripts")

# Các khâu nối tiếp nhau; cộng lại đúng bằng total.
WS_STAGES = {
    "wait": "Chờ xác nhận nghỉ",
    "extract_queue": "Frame chốt chờ tới lượt trích",
    "extract": "Trích keypoint của frame chốt (extract)",
    "client": "App chuyển luồng và gom chunk",
    "network": "Mạng, mã hoá và kiểm JSON hai đầu (network)",
    "server_other": "Server: hàng đợi, giải mã frame, phân đoạn",
    "normalize": "Chuẩn hoá (normalize)",
    "infer": "Suy luận (infer)",
    "ui": "Từ lúc app nhận kết quả tới lúc vẽ xong thẻ (UI)",
}
REST_STAGES = {
    "client": "App dựng và mã hoá yêu cầu",
    **{key: WS_STAGES[key] for key in ("network",)},
    "server_other": "Server: giải mã yêu cầu, hàng đợi",
    **{key: WS_STAGES[key] for key in ("normalize", "infer", "ui")},
}
EXTRA = {
    "total": "**Tổng**",
    "after_boundary": "Tổng trừ khâu chờ nghỉ (tính toán sau ranh giới)",
    "rest_detect": "Ngoài tổng: tay dừng thật tới lúc segmenter thấy yên",
}


class RunError(Exception):
    """Không chạy được phép đo."""


# --- mốc thời gian ---------------------------------------------------------------------------


@dataclass(slots=True)
class Probe:
    """Mốc time.perf_counter() (giây) ghi từ các luồng của app. Không giữ ảnh hay keypoint."""

    captured: list[float] = field(default_factory=list)  # theo seq của camera
    frame_index: list[int] = field(default_factory=list)  # vị trí frame trong clip; -1: camera
    decode_ms: list[float] = field(default_factory=list)
    extracted: dict[int, tuple[float, float]] = field(default_factory=dict)  # theo t_ms camera
    seqs: dict[int, int] = field(default_factory=dict)  # t_ms camera -> seq
    chunks: list[tuple[int, float]] = field(default_factory=list)  # (t_ms cuối theo phiên, lúc gửi)
    pose_frames: int = 0
    _images: dict[int, int] = field(default_factory=dict)

    def add_frame(self, image: Any, index: int = -1) -> None:
        self._images[id(image)] = index
        self.frame_index.append(index)
        self.captured.append(time.perf_counter())

    def index_of(self, image: Any) -> int:
        """Ảnh còn sống khi gọi nên id chưa bị dùng lại."""
        return self._images[id(image)]


@dataclass(slots=True)
class Turn:
    """Một kết quả: các mốc phía app cộng Timing server trả về."""

    result: SegmentResult
    received: float
    pressed: float = 0.0  # REST: lúc bấm Kết thúc
    sent: float = 0.0  # REST: lúc yêu cầu bắt đầu đi
    painted: float | None = None

    @property
    def valid(self) -> bool:
        return self.painted is not None and self.result.status is not SegmentStatus.INVALID_INPUT


def _after_reply(turn: Turn, sent: float) -> dict[str, float]:
    assert turn.painted is not None
    timing = turn.result.timing
    return {
        "network": (turn.received - sent) * 1000 - timing.total_ms,
        "server_other": timing.total_ms - timing.normalize_ms - timing.infer_ms,
        "normalize": timing.normalize_ms,
        "infer": timing.infer_ms,
        "ui": (turn.painted - turn.received) * 1000,
    }


def ws_stages(turn: Turn, probe: Probe, origin_ms: int, rest_index: int | None) -> dict[str, float]:
    """origin_ms: t_ms camera của frame đầu phiên. rest_index: frame đầu tiên tay dừng thật."""
    assert turn.painted is not None
    end_ms = turn.result.t_end_ms
    decided_ms = end_ms + round(turn.result.timing.wait_ms)
    rest_seq, decided_seq = (probe.seqs[origin_ms + t] for t in (end_ms, decided_ms))
    rest, decided = probe.captured[rest_seq], probe.captured[decided_seq]
    began, done = probe.extracted[origin_ms + decided_ms]
    sent = next(at for last_ms, at in probe.chunks if last_ms >= decided_ms)
    stages = {
        "wait": (decided - rest) * 1000,
        "extract_queue": (began - decided) * 1000,
        "extract": (done - began) * 1000,
        "client": (sent - done) * 1000,
        **_after_reply(turn, sent),
        "total": (turn.painted - rest) * 1000,
        "after_boundary": (turn.painted - decided) * 1000,
    }
    if rest_index is not None:
        stops = [s for s in range(decided_seq + 1) if probe.frame_index[s] == rest_index]
        if stops:
            stages["rest_detect"] = (rest - probe.captured[stops[-1]]) * 1000
    return stages


def rest_stages(turn: Turn) -> dict[str, float]:
    assert turn.painted is not None
    return {
        "client": (turn.sent - turn.pressed) * 1000,
        **_after_reply(turn, turn.sent),
        "total": (turn.painted - turn.pressed) * 1000,
    }


def stat(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    p50, p95 = np.percentile(values, [50, 95])
    return {
        "n": len(values),
        "p50_ms": round(float(p50), 2),
        "p95_ms": round(float(p95), 2),
        "max_ms": round(max(values), 2),
    }


@dataclass(slots=True)
class Outcome:
    """Một đường (WS hoặc REST) sau khi bỏ lượt làm nóng."""

    turns: list[Turn]
    stages: list[dict[str, float]]
    errors: Counter[str]

    def report(self, wanted: int) -> dict[str, Any]:
        names = dict.fromkeys(name for row in self.stages for name in row)
        return {
            "wanted": wanted,
            "results": len(self.turns),
            "valid": len(self.stages),
            "complete": len(self.stages) >= wanted,
            "status": dict(Counter(turn.result.status.value for turn in self.turns)),
            "errors": dict(self.errors),
            "stages": {name: stat([r[name] for r in self.stages if name in r]) for name in names},
        }


# --- nguồn hình và bộ trích có đồng hồ -------------------------------------------------------


class ClipLoop:
    """Phát lặp một tệp video theo đúng nhịp fps, thay cho camera."""

    def __init__(self, path: Path, probe: Probe) -> None:
        import cv2

        self._path, self._probe = path, probe
        self._index = -1
        self._capture: Any = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        if not self._capture.isOpened():
            raise RunError("không mở được video")  # không nêu tên tệp
        fps = float(self._capture.get(cv2.CAP_PROP_FPS))
        self.fps = fps if 0 < fps <= 240 else 30.0
        self._due = time.perf_counter()

    def _rewind(self) -> None:
        import cv2

        self.close()
        self._capture = cv2.VideoCapture(str(self._path), cv2.CAP_FFMPEG)
        self._index = -1

    def read(self) -> Any:
        for _ in range(2):
            began = time.perf_counter()
            ok, image = self._capture.read()
            if ok:
                break
            self._rewind()
        else:
            raise RunError("video không có frame")
        now = time.perf_counter()
        self._probe.decode_ms.append((now - began) * 1000)
        self._index += 1
        self._due = max(self._due + 1 / self.fps, now)  # giải mã chậm thì lùi lịch, không dồn frame
        time.sleep(max(0.0, self._due - now))
        self._probe.add_frame(image, self._index)
        return image

    def close(self) -> None:
        self._capture.release()


class TimedCamera:
    def __init__(self, inner: "FrameSource", probe: Probe) -> None:
        self._inner, self._probe = inner, probe
        self.fps = inner.fps

    def read(self) -> Any | None:
        image = self._inner.read()
        if image is not None:
            self._probe.add_frame(image)
        return image

    def close(self) -> None:
        self._inner.close()


@dataclass(frozen=True, slots=True)
class ScriptMarks:
    points: Any
    mask: Any


class TimedExtractor:
    def __init__(self, inner: "Extractor", probe: Probe, script: KeypointArrays | None) -> None:
        self._inner, self._probe, self._script = inner, probe, script

    def process(self, frame_bgr: Any, t_ms: int) -> "Landmarks":
        began = time.perf_counter()
        marks = self._inner.process(frame_bgr, t_ms)
        self._probe.extracted[t_ms] = (began, time.perf_counter())
        self._probe.pose_frames += bool(marks.mask[11] and marks.mask[12])
        if self._script is None:
            return marks
        index = self._probe.index_of(frame_bgr)
        return ScriptMarks(self._script.points[index], self._script.mask[index])

    def close(self) -> None:
        self._inner.close()


class TimedBackend:
    """Bấm giờ bộ trích thật. Có script thì kết quả trích được thay bằng keypoint tổng hợp, vì
    MediaPipe không thấy người trong hình que; thời gian trích vẫn là thời gian chạy thật."""

    def __init__(
        self, inner: "KeypointBackend", probe: Probe, script: KeypointArrays | None
    ) -> None:
        self._inner, self._probe, self._script = inner, probe, script

    @property
    def extractor_version(self) -> str:
        return self._inner.extractor_version

    def create(self) -> TimedExtractor:
        return TimedExtractor(self._inner.create(), self._probe, self._script)

    def extract_video(
        self,
        path: Path,
        *,
        progress: Callable[[int, int | None], None],
        cancelled: Callable[[], bool],
    ) -> "ExtractedVideo":
        return self._inner.extract_video(path, progress=progress, cancelled=cancelled)


def scripted_sign(min_pause_ms: int) -> KeypointArrays:
    """Một vòng vẫy tay rồi đứng yên đủ lâu, ở 30 fps; lặp lại thành phiên có nhịp nghỉ."""
    from services.api.engine import warmup_sequence

    base = warmup_sequence()
    hold = round((min_pause_ms + REST_MARGIN_MS) * 30 / 1000)
    index = np.r_[np.arange(SIGN_FRAMES), np.full(hold, SIGN_FRAMES - 1)]
    t_ms = np.arange(len(index), dtype=np.int64) * 33
    return KeypointArrays(base.points[index], base.mask[index], t_ms, base.width, base.height)


def write_script_clip(script: KeypointArrays, path: Path) -> None:
    import cv2

    size = (script.width, script.height)
    writer = cv2.VideoWriter(str(path), cv2.CAP_FFMPEG, cv2.VideoWriter.fourcc(*"mp4v"), 30, size)
    if not writer.isOpened():
        raise RunError("OpenCV không ghi được clip tổng hợp")
    for points in script.points:
        image = np.full((script.height, script.width, 3), 200, np.uint8)
        at = [(int(x * size[0]), int(y * size[1])) for x, y in points[:, :2]]
        cv2.circle(image, (at[0][0], at[0][1]), 40, (90, 120, 160), -1)
        for a, b in ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24)):
            cv2.line(image, at[a], at[b], (60, 60, 60), 16)
        writer.write(image)
    writer.release()


# --- điều khiển app --------------------------------------------------------------------------


def wait_until(condition: Callable[[], object], timeout_s: float) -> bool:
    """Chạy vòng lặp sự kiện thật của Qt: không ngủ chen vào nên không làm lệch thời gian UI."""
    from PySide6.QtCore import QEventLoop, QTimer

    loop, deadline = QEventLoop(), time.monotonic() + timeout_s
    timer = QTimer(interval=10)
    timer.timeout.connect(lambda: loop.quit() if condition() or time.monotonic() > deadline else 0)
    timer.start()
    if not condition():
        loop.exec()
    timer.stop()
    return bool(condition())


def mark_measuring(window: Any) -> None:
    """Báo trên tiêu đề và bỏ nút thu nhỏ, đóng để cửa sổ đo không bị tắt nhầm.

    Cửa sổ bị thu nhỏ thì Qt không vẽ thẻ và lượt đo không dùng được."""
    from PySide6.QtCore import Qt

    window.setWindowTitle("Signora: ĐANG ĐO ĐỘ TRỄ, đừng thu nhỏ hay đóng")
    window.setWindowFlags(
        Qt.WindowType.Window | Qt.WindowType.CustomizeWindowHint | Qt.WindowType.WindowTitleHint
    )


def on_painted(widget: Any, done: Callable[[float], None]) -> None:
    """Gọi done sau khi Qt vẽ xong lượt đầu tiên có widget này."""
    from PySide6.QtCore import QEvent, QObject, QTimer

    class Watch(QObject):
        def eventFilter(self, _: QObject, event: QEvent) -> bool:
            if event.type() == QEvent.Type.Paint:
                widget.removeEventFilter(self)
                # Hẹn 0 ms chạy khi cả lượt vẽ của cửa sổ đã xong, không phải lúc bắt đầu vẽ.
                QTimer.singleShot(0, lambda: done(time.perf_counter()))
            return False

    widget.installEventFilter(Watch(widget))


def error_name(error: Any) -> str:
    return error.code.value if error.code else "connection"


def run_stream(
    window: "MainWindow", probe: Probe, count: int, warmup: int, timeout_s: float
) -> tuple[list[Turn], Counter[str], int]:
    """Tab Chuỗi ký hiệu, một phiên. Trả mọi lượt kể cả làm nóng, lỗi, và origin_ms của phiên."""
    from apps.desktop import sequence_tab
    from apps.desktop.stream import Failed, Notice, StreamEvent, StreamSession
    from signora.contracts.sequence import Frame

    tab = window.sequence
    turns: list[Turn] = []
    received: dict[int, float] = {}
    errors: Counter[str] = Counter()
    stopped = False

    class TimedSession(StreamSession):
        """Chỉ ghi mốc; mọi việc vẫn do StreamSession làm."""

        async def _send_frames(self, socket: Any, frames: list[Frame]) -> None:
            if frames:
                probe.chunks.append((frames[-1].t_ms, time.perf_counter()))
            await super()._send_frames(socket, frames)

        def _emit(self, event: StreamEvent) -> None:
            if isinstance(event, SegmentResult):
                received[event.segment_id] = time.perf_counter()
            super()._emit(event)

    def on_event(_: str, event: StreamEvent) -> None:
        """Chạy ngay sau SequenceTab._on_event trên luồng UI: thẻ đã tạo, chưa vẽ."""
        nonlocal stopped
        if isinstance(event, SegmentResult):
            turn = Turn(event, received[event.segment_id])
            if window.isMinimized() or not window.isVisible():
                errors["window_hidden"] += 1
            turns.append(turn)
            card = tab._flow.itemAt(tab._flow.count() - 1)
            assert card is not None

            def painted(at: float) -> None:
                turn.painted = at
                if len(tab.deck.cards) >= SENTENCE:
                    tab.clear.click()

            on_painted(card.widget(), painted)
        elif isinstance(event, Notice | Failed):
            errors[error_name(event.error)] += 1
            stopped = stopped or isinstance(event, Failed)

    with patch.object(sequence_tab, "StreamSession", TimedSession):
        window.tabs.setCurrentWidget(tab)
        tab._event.connect(on_event)
        tab.panel.toggle()
        wait_until(
            lambda: stopped or sum(turn.valid for turn in turns[warmup:]) >= count, timeout_s
        )
        origin = tab._clock._origin
        tab.panel.abort()
    if origin is None:
        errors["no_frames"] += 1
    return turns, errors, origin[1] if origin else 0


def one_word(window: "MainWindow") -> Turn | str:
    """Một lượt ở tab Một từ. Trả tên lỗi khi không có kết quả."""
    tab, client = window.word, window.context.client
    marks: list[float] = []
    failed: list[str] = []
    turns: list[Turn] = []
    request = client._request

    async def timed_request(method: str, path: str, body: str | None = None) -> bytes:
        began = time.perf_counter()
        content = await request(method, path, body)
        marks[:] = [began, time.perf_counter()]
        return content

    def on_done(result: SegmentResult) -> None:
        turn = Turn(result, marks[1], pressed, marks[0])
        turns.append(turn)
        on_painted(tab._result.itemAt(0).widget(), lambda at: setattr(turn, "painted", at))

    tab.panel.toggle()
    wait_until(lambda: False, WORD_TURN_S)
    with patch.object(client, "_request", timed_request):
        pressed = time.perf_counter()
        tab.panel.toggle()
        if tab._task is None:
            return "no_frames"
        # Nối sau WordTab nên chạy khi thẻ đã tạo, chưa vẽ.
        tab._task.done.connect(on_done)
        tab._task.failed.connect(lambda error: failed.append(error_name(error)))
        wait_until(lambda: failed or (turns and turns[0].painted is not None), 30)
    if turns:
        return turns[0]
    return failed[0] if failed else "timeout"


def run_words(
    window: "MainWindow", count: int, warmup: int, timeout_s: float
) -> tuple[list[Turn], Counter[str]]:
    """Tab Một từ: ghi một lượt, bấm Kết thúc, chờ kết quả vẽ xong rồi mới sang lượt kế."""
    tab = window.word
    window.tabs.setCurrentWidget(tab)
    turns: list[Turn] = []
    errors: Counter[str] = Counter()
    deadline = time.monotonic() + timeout_s
    while sum(turn.valid for turn in turns[warmup:]) < count and time.monotonic() < deadline:
        if not wait_until(tab.panel._can_start, 10):
            errors["not_ready"] += 1
            break
        outcome = one_word(window)
        if isinstance(outcome, Turn):
            turns.append(outcome)
        else:
            errors[outcome] += 1
            if errors.total() > MAX_ERRORS:
                break
            tab.panel.abort()
        tab.discard()
    return turns, errors


def count_problems(turns: Sequence[Turn], errors: Counter[str]) -> Counter[str]:
    result = Counter(errors)
    result["invalid_input"] = sum(
        turn.result.status is SegmentStatus.INVALID_INPUT for turn in turns
    )
    result["no_paint"] = sum(turn.painted is None for turn in turns)
    return +result


def missed_signs(turns: Sequence[Turn], probe: Probe, origin_ms: int, rest_index: int) -> int:
    """Chỉ nguồn tổng hợp: số lần tay dừng giữa kết quả đầu và cuối mà không ra đoạn nào."""
    if not turns:
        return 0
    first, last = (
        probe.seqs[origin_ms + t.result.t_end_ms + round(t.result.timing.wait_ms)]
        for t in (turns[0], turns[-1])
    )
    stops = sum(index == rest_index for index in probe.frame_index[first + 1 : last + 1])
    return max(0, stops - (len(turns) - 1))


# --- API, máy, mã ----------------------------------------------------------------------------


def _serve() -> None:
    from services.api.__main__ import main

    def follow_parent() -> None:
        if parent := multiprocessing.parent_process():
            parent.join()
        os._exit(1)

    # Phép đo bị dừng ngang thì API không được sống tiếp một mình.
    threading.Thread(target=follow_parent, daemon=True).start()
    main()


@contextmanager
def local_api(bundle: Path, manifest: BundleManifest) -> Iterator[tuple[str, int]]:
    """API thật ở tiến trình riêng, cổng loopback trống. multiprocessing cho đúng pid của Python,
    còn python.exe trong venv chỉ là trình khởi động nên đo RAM theo nó sẽ sai."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])
    values = {
        "HOST": "127.0.0.1",
        "PORT": str(port),
        "BUNDLE_DIR": str(bundle),
        "EXPECTED_DIGEST": bundle_digest(bundle),
        "EXPECTED_ROLE": manifest.model_role,
        "LOG_LEVEL": "WARNING",
        "DATABASE_URL": "",
    }
    saved = {name: os.environ.get(f"SIGNORA_{name}") for name in values}
    os.environ.update({f"SIGNORA_{name}": value for name, value in values.items()})
    process = multiprocessing.get_context("spawn").Process(target=_serve, daemon=True)
    try:
        process.start()
        assert process.pid is not None
        yield f"http://127.0.0.1:{port}", process.pid
    finally:
        process.terminate()
        process.join(10)
        for name, value in saved.items():
            if value is None:
                del os.environ[f"SIGNORA_{name}"]
            else:
                os.environ[f"SIGNORA_{name}"] = value


def machine_memory_mb() -> tuple[int, int] | None:
    """(tổng, còn trống) của máy."""
    if sys.platform != "win32":
        return None
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_ulong),
            ("load", ctypes.c_ulong),
            *((name, ctypes.c_ulonglong) for name in ("total", "avail", "a", "b", "c", "d", "e")),
        ]

    status = Status(length=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return int(status.total) >> 20, int(status.avail) >> 20


def peak_memory_mb(pid: int) -> int | None:
    """Working set đỉnh từ lúc tiến trình bắt đầu."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [
            ("size", wintypes.DWORD),
            ("faults", wintypes.DWORD),
            ("peak_working_set", ctypes.c_size_t),
            *((name, ctypes.c_size_t) for name in "abcdefg"),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.K32GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        counters = Counters(size=ctypes.sizeof(Counters))
        ok = kernel.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.size)
        return int(counters.peak_working_set) >> 20 if ok else None
    finally:
        kernel.CloseHandle(handle)


def parse_memory_usage(line: str) -> float | None:
    """'318.5MiB / 2GiB' của docker stats, có thể lẫn mã điều khiển màn hình -> MB như nơi khác."""
    found = re.search(r"([\d.]+)([KMGT]?)i?B / ", line)
    if found is None or not float(found[1]):
        return None  # docker báo 0B trước khi có số đầu tiên
    return float(found[1]) * 1024.0 ** (" KMGT".index(found[2] or " ") - 2)


@contextmanager
def container_memory(api_url: str) -> Iterator[list[float]]:
    """RAM (MB) mà docker stats báo khoảng mỗi giây cho container mở cổng của api_url trên máy này.

    Danh sách rỗng khi API không chạy trong Docker của máy hoặc Docker không trả lời."""
    url = urlsplit(api_url)
    samples: list[float] = []
    ids: list[str] = []
    if url.hostname in ("127.0.0.1", "localhost", "::1"):
        command = [*DOCKER, "ps", "--filter", f"publish={url.port or 80}", "--format", "{{.ID}}"]
        with suppress(OSError, subprocess.TimeoutExpired):
            ids = subprocess.run(command, capture_output=True, text=True, timeout=15).stdout.split()
    if len(ids) != 1:
        yield samples
        return
    # Một tiến trình chạy suốt lượt đo, đỡ tốn CPU hơn gọi lại --no-stream mỗi giây.
    process = subprocess.Popen(
        [*DOCKER, "stats", "--format", "{{.MemUsage}}", ids[0]],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
    )
    assert process.stdout is not None
    lines = process.stdout

    def follow() -> None:
        for line in lines:
            if (value := parse_memory_usage(line)) is not None:
                samples.append(value)

    reader = threading.Thread(target=follow, daemon=True)
    reader.start()
    try:
        yield samples
    finally:
        process.terminate()
        process.wait(10)
        reader.join(10)
        lines.close()


def machine_info() -> dict[str, Any]:
    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg

        path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            cpu = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    memory = machine_memory_mb()
    packages = {}
    for name in ("mediapipe", "opencv-contrib-python", "PySide6", "numpy", "torch"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "absent"
    return {
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "ram_mb": memory[0] if memory else None,
        "os": platform.platform(),
        "python": platform.python_version(),
        "packages": packages,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
    }


def code_sha() -> str:
    """Có hậu tố -dirty khi mã chạy trong phép đo còn thay đổi chưa commit."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    dirty = git("status", "--porcelain", "--", *CODE_PATHS)
    return git("rev-parse", "HEAD") + ("-dirty" if dirty else "")


def is_synthetic(manifest: BundleManifest) -> bool:
    return manifest.vocabulary_version.startswith("synthetic")


# --- chạy và xuất ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Plan:
    bundle: Path
    out: Path = DEFAULT_OUT
    count: int = MIN_OFFICIAL
    warmup: int = 5
    max_minutes: float = 15.0  # cho mỗi đường
    video: Path | None = None
    camera: int | None = None
    api_url: str | None = None
    api_ref: str | None = None
    official: bool = False

    @property
    def data_kind(self) -> str:
        if self.camera is not None:
            return "camera"
        return "synthetic" if self.video is None else "video"


def refusals(plan: Plan, manifest: BundleManifest, sha: str) -> list[str]:
    """Lý do lượt này không được ghi là số đo chính thức."""
    checks = [
        (is_synthetic(manifest), "bundle tổng hợp"),
        (plan.data_kind == "synthetic", "nguồn hình tổng hợp, cần --video hoặc --camera"),
        (sha.endswith("-dirty"), "mã còn thay đổi chưa commit"),
        (plan.count < MIN_OFFICIAL, f"--count dưới {MIN_OFFICIAL}"),
        (plan.warmup < 1, "không làm nóng"),
        (
            plan.api_url is not None and not plan.api_ref,
            "API ngoài cần --api-ref",
        ),
    ]
    return [reason for bad, reason in checks if bad]


def labels(plan: Plan, manifest: BundleManifest) -> list[str]:
    result = []
    if not plan.official:
        result.append("CHẠY THỬ: máy có thể đang chạy việc khác, không dùng làm số đo của dự án.")
    if is_synthetic(manifest):
        result.append("BUNDLE TỔNG HỢP: normalize/infer không phải của mô hình phát hành.")
    if plan.data_kind == "synthetic":
        result.append(
            "HÌNH TỔNG HỢP: MediaPipe chạy trên hình que không có người nên thường bỏ qua bước tìm "
            "tay và mặt; người thật có thể chậm hơn. Keypoint đưa vào segmenter là chuỗi tổng hợp."
        )
    return result


def not_measured(plan: Plan, api_samples: int = 0) -> list[str]:
    result = [
        "Từ lúc ánh sáng vào camera tới lúc app nhận frame (phơi sáng, driver, USB).",
        "Từ lúc Qt vẽ xong tới lúc màn hình đổi điểm ảnh (compositor, tần số quét).",
        "REST không có bước chờ nghỉ: người dùng tự bấm Kết thúc, mốc đầu là lúc bấm.",
        "Kiểm JSON phía server ở WS nằm trước mốc nhận của server nên gộp vào network.",
    ]
    if plan.camera is not None:
        result.append("Decode của camera: read() gồm cả thời gian chờ frame kế, không tách được.")
    if plan.data_kind != "synthetic":
        result.append("Tay dừng thật tới lúc segmenter thấy yên: cần mốc gán tay (SN-032).")
    if plan.api_url is not None and api_samples:
        result.append("Đỉnh RAM ngắn hơn một giây của API: docker stats chỉ báo mỗi giây một số.")
    elif plan.api_url is not None:
        result.append("RAM của API ngoài: không thấy container mở cổng này trong Docker của máy.")
    return result


def measure(plan: Plan, inner: "KeypointBackend | None" = None) -> dict[str, Any]:
    """inner: bộ trích thay MediaPipe, chỉ dùng trong test."""
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtWidgets import QApplication

    from apps.desktop.backend import MediaPipeBackend
    from apps.desktop.camera import CameraState, OpenCvCamera
    from apps.desktop.config import Settings, ensure_ascii_cwd
    from apps.desktop.main_window import MainWindow
    from apps.desktop.theme import apply_theme

    plan = replace(plan, bundle=plan.bundle.resolve(), video=plan.video and plan.video.resolve())
    manifest = load_bundle(plan.bundle).manifest
    sha = code_sha()
    if plan.official and (reasons := refusals(plan, manifest, sha)):
        raise RunError("không thể đo chính thức: " + "; ".join(reasons))
    ensure_ascii_cwd()
    probe = Probe()
    script = (
        scripted_sign(manifest.segmentation.min_pause_ms)
        if not (plan.video or plan.camera is not None)
        else None
    )
    rest_index = SIGN_FRAMES - 1 if script else None
    backend = TimedBackend(inner or MediaPipeBackend(), probe, script)
    created = datetime.now(UTC)
    available: list[int] = []

    def sample_memory() -> None:
        if memory := machine_memory_mb():
            available.append(memory[1])

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        clip = plan.video or Path(folder) / "script.mp4"
        if script:
            write_script_clip(script, clip)

        def open_source() -> "FrameSource":
            if plan.camera is not None:
                return TimedCamera(OpenCvCamera(plan.camera), probe)
            return ClipLoop(clip, probe)

        app = QApplication.instance() or QApplication(sys.argv[:1])
        apply_theme(app)

        def drive(url: str, api_pid: int | None) -> dict[str, Any]:
            window = MainWindow(Settings(api_url=url, countdown_s=0), backend, open_source)
            window.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
            mark_measuring(window)
            window.resize(1366, 768)
            window.show()
            window.camera.tracked.connect(lambda f: probe.seqs.__setitem__(f.t_ms, f.seq))
            sampler = QTimer(window, interval=1000)
            sampler.timeout.connect(sample_memory)
            sampler.start()
            sample_memory()
            try:
                if not wait_until(lambda: window.context.ready, 90):
                    raise RunError(f"API không sẵn sàng: {window.context.problem}")
                info = window.context.version
                if info != manifest.version_info():
                    raise RunError("API đang chạy bundle khác với --bundle")
                window.camera.start()
                if not wait_until(lambda: window.camera.state is CameraState.ON, 60):
                    raise RunError(f"nguồn hình không chạy: {window.camera.problem}")
                limit = plan.max_minutes * 60
                turns, errors, origin = run_stream(window, probe, plan.count, plan.warmup, limit)
                turns = turns[plan.warmup :]
                problems = count_problems(turns, errors)
                if rest_index is not None and (
                    missed := missed_signs(turns, probe, origin, rest_index)
                ):
                    problems["missed_signs"] = missed
                good = [t for t in turns if t.valid]
                stages = [ws_stages(t, probe, origin, rest_index) for t in good]
                ws = Outcome(turns, stages, problems).report(plan.count)
                turns, errors = run_words(window, plan.count, plan.warmup, limit)
                turns = turns[plan.warmup :]
                stages = [rest_stages(t) for t in turns if t.valid]
                rest = Outcome(turns, stages, count_problems(turns, errors)).report(plan.count)
                peaks = {
                    "app_peak_mb": peak_memory_mb(os.getpid()),
                    "api_peak_mb": peak_memory_mb(api_pid) if api_pid else None,
                    "api_source": "process" if api_pid else None,
                    "api_samples": 0,
                }
            finally:
                window.close()
            return {"ws": ws, "rest": rest, "memory": peaks, "platform": app.platformName()}

        if plan.api_url is not None:
            with container_memory(plan.api_url) as samples:
                measured = drive(plan.api_url, None)
            if samples:
                measured["memory"] |= {
                    "api_peak_mb": round(max(samples)),
                    "api_source": "docker_stats",
                    "api_samples": len(samples),
                }
        else:
            with local_api(plan.bundle, manifest) as (url, pid):
                measured = drive(url, pid)

    extract = [(done - began) * 1000 for began, done in probe.extracted.values()]
    return {
        "format": "signora-latency-v1",
        "run_kind": "official" if plan.official else "trial",
        "labels": labels(plan, manifest),
        "created_at": created.isoformat(timespec="seconds"),
        "seconds": round((datetime.now(UTC) - created).total_seconds()),
        "data_kind": plan.data_kind,
        "code_sha": sha,
        "bundle": {
            "version": manifest.bundle_version,
            "digest": bundle_digest(plan.bundle),
            "model_role": manifest.model_role,
            "model_kind": manifest.model_kind,
            "data_kind": "synthetic" if is_synthetic(manifest) else "viesign",
            "code_sha": manifest.code_sha,
            "min_pause_ms": manifest.segmentation.min_pause_ms,
        },
        "api": {"mode": "external" if plan.api_url else "local_process", "ref": plan.api_ref},
        "machine": machine_info() | {"qt_platform": measured["platform"]},
        "settings": {"batch": 1, "warmup": plan.warmup, "count": plan.count},
        "frames": {
            "captured": len(probe.captured),
            "extracted": len(probe.extracted),
            "with_person": probe.pose_frames,
            "decode": stat(probe.decode_ms),
            "extract": stat(extract),
        },
        "ws": measured["ws"],
        "rest": measured["rest"],
        "memory": measured["memory"] | {"machine_min_available_mb": min(available, default=None)},
        "not_measured": not_measured(plan, measured["memory"]["api_samples"]),
    }


def _row(name: str, value: dict[str, float] | None) -> str:
    if value is None:
        return f"| {name} | chưa đo | chưa đo | chưa đo | 0 |"
    cells = [f"{value[key]:.1f}".replace(".", ",") for key in ("p50_ms", "p95_ms", "max_ms")]
    return f"| {name} | {' | '.join(cells)} | {value['n']:.0f} |"


HEAD = ["| Khâu | p50 (ms) | p95 (ms) | Lớn nhất (ms) | Mẫu |", "|---|---|---|---|---|"]


def _path_table(title: str, part: dict[str, Any], names: dict[str, str]) -> list[str]:
    known = names | {key: name for key, name in EXTRA.items() if key in part["stages"]}
    errors = ", ".join(f"{k}: {v}" for k, v in part["errors"].items()) or "không"
    status = ", ".join(f"{k}: {v}" for k, v in part["status"].items()) or "không có"
    lines = [
        f"## {title}",
        "",
        f"Hợp lệ {part['valid']}/{part['results']} kết quả, cần {part['wanted']}"
        f"{'' if part['complete'] else ' (**CHƯA ĐỦ**)'}. Trạng thái: {status}. Lỗi: {errors}.",
        "",
        *HEAD,
    ]
    return [*lines, *(_row(name, part["stages"].get(key)) for key, name in known.items()), ""]


def render_markdown(output: dict[str, Any]) -> str:
    bundle, machine, memory = output["bundle"], output["machine"], output["memory"]
    frames = output["frames"]

    def mb(value: int | None) -> str:
        return "chưa đo" if value is None else f"{value} MB"

    docker = f" (docker stats, {memory['api_samples']} lần đọc)" if memory["api_samples"] else ""
    kind = "chính thức" if output["run_kind"] == "official" else "CHẠY THỬ"
    lines = [f"# Độ trễ nhận diện ({kind})", ""]
    lines += [line for text in output["labels"] for line in (f"**{text}**", "")]
    lines += [
        f"- Lúc đo: {output['created_at']}, {output['seconds']} s; mã `{output['code_sha']}`",
        f"- Bundle `{bundle['version']}` ({bundle['model_role']}, {bundle['model_kind']}, dữ liệu "
        f"{bundle['data_kind']}), digest `{bundle['digest']}`, nghỉ {bundle['min_pause_ms']} ms",
        f"- API: {output['api']['mode']}, ref {output['api']['ref'] or 'cùng mã'}",
        f"- Nguồn hình: {output['data_kind']}; batch 1; bỏ {output['settings']['warmup']} lượt "
        "làm nóng mỗi đường",
        f"- Máy: {machine['cpu']}, {machine['logical_cpus']} luồng, RAM {mb(machine['ram_mb'])}, "
        f"{machine['os']}, Qt {machine['qt_platform']}",
        f"- RAM đỉnh: app {mb(memory['app_peak_mb'])}, API {mb(memory['api_peak_mb'])}{docker}; "
        f"RAM trống thấp nhất của máy {mb(memory['machine_min_available_mb'])}",
        f"- Frame: đọc {frames['captured']}, trích {frames['extracted']}, MediaPipe thấy người ở "
        f"{frames['with_person']}",
        "",
        *_path_table("Chuỗi ký hiệu (WS): từ đầu nghỉ tới thẻ", output["ws"], WS_STAGES),
        *_path_table("Một từ (REST): từ lúc bấm Kết thúc tới kết quả", output["rest"], REST_STAGES),
        "## Mỗi frame",
        "",
        *HEAD,
        _row("Giải mã video (decode)", frames["decode"]),
        _row("Trích keypoint (extract)", frames["extract"]),
        "",
        "Các khâu cộng lại bằng tổng ở từng lượt; p50/p95 của các khâu không cộng được với nhau.",
        "",
        "## Chưa đo được",
        "",
        *(f"- {text}" for text in output["not_measured"]),
        "",
    ]
    return "\n".join(lines)


def write_outputs(output: dict[str, Any], directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.fromisoformat(output["created_at"]).strftime("%Y%m%dT%H%M%SZ")
    path = directory / f"{stamp}-{output['run_kind']}-{output['data_kind']}.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    path.with_suffix(".md").write_text(render_markdown(output), encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--count", type=int, default=MIN_OFFICIAL, help="lượt hợp lệ mỗi đường")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--max-minutes", type=float, default=15.0, help="trần cho mỗi đường")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--video", type=Path, help="tệp có nhịp nghỉ, được phát lặp như camera")
    source.add_argument("--camera", type=int, metavar="INDEX")
    parser.add_argument("--api-url", help="API đang chạy sẵn (Compose); mặc định tự mở API riêng")
    parser.add_argument("--api-ref", help="SHA hoặc digest image của API ngoài")
    parser.add_argument("--official", action="store_true")
    args = parser.parse_args(argv)
    if args.count < 1 or args.warmup < 0:
        parser.error("--count phải >= 1 và --warmup >= 0")
    if args.video is not None and not args.video.is_file():
        parser.error("không thấy tệp --video")
    out = args.out.resolve()  # trước khi app đổi thư mục làm việc
    try:
        output = measure(Plan(**{**vars(args), "out": out}))
    except (RunError, BundleError) as error:
        parser.exit(2, f"{error}\n")
    path = write_outputs(output, out)
    print(path.with_suffix(".md").read_text(encoding="utf-8"))
    print(path)
    return 0 if output["ws"]["complete"] and output["rest"]["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
