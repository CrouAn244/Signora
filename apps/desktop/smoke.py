"""Tự kiểm bản đóng gói bằng dữ liệu tổng hợp: model, MediaPipe, Qt, phát clip, thư viện bị cấm.

Có SIGNORA_API_URL thì kiểm thêm đường REST và WebSocket tới API đó.
"""

import importlib.util
import json
import math
import os
import platform
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any

from apps.desktop.config import Settings, app_dir, ensure_ascii_cwd, model_path

SIZE = (640, 480)
FORBIDDEN = ("torch", "sklearn", "mlflow", "fastapi", "transformers")
# (đuôi tệp, fourcc, dùng Media Foundation của Windows để mã hoá)
CLIPS = (
    (".mp4", "mp4v", False),
    (".webm", "VP80", False),
    (".mp4", "VP90", False),
    (".mp4", "H264", True),
)


def _frame(index: int) -> Any:
    import cv2
    import numpy as np

    image = np.full((SIZE[1], SIZE[0], 3), 200, np.uint8)
    x = 320 + int(40 * math.sin(index / 5))
    cv2.circle(image, (x, 120), 40, (90, 120, 160), -1)
    for end in ((x, 330), (x - 110, 260 - index), (x + 110, 260 + index)):
        cv2.line(image, (x, 180), end, (60, 60, 60), 16)
    return image


def _write_clip(path: Path, codec: str, media_foundation: bool) -> None:
    import cv2

    api = cv2.CAP_MSMF if media_foundation else cv2.CAP_FFMPEG
    writer = cv2.VideoWriter(str(path), api, cv2.VideoWriter.fourcc(*codec), 25, SIZE)
    if not writer.isOpened():
        raise RuntimeError(f"không mã hoá được clip thử {codec}")
    for index in range(30):
        writer.write(_frame(index))
    writer.release()


class Smoke:
    def __init__(self) -> None:
        self.checks: list[dict[str, object]] = []
        self.sequence: Any = None

    def run(self, name: str, check: Callable[[], str]) -> None:
        started = time.perf_counter()
        try:
            ok, detail = True, check()
        except Exception as error:
            ok, detail = False, f"{type(error).__name__}: {error}"
        elapsed = round((time.perf_counter() - started) * 1000)
        self.checks.append({"name": name, "ok": ok, "detail": detail, "ms": elapsed})

    @staticmethod
    def forbidden() -> str:
        found = [name for name in FORBIDDEN if importlib.util.find_spec(name)]
        if found and getattr(sys, "frozen", False):
            raise RuntimeError(f"bản đóng gói lẫn thư viện không được kèm: {found}")
        return "không có thư viện huấn luyện hoặc server" if not found else "đang chạy từ mã nguồn"

    def mediapipe(self, folder: Path) -> str:
        """Đi đúng đường của app: nạp model có kiểm hash, trích từ tệp ở đường dẫn có dấu."""
        from apps.desktop.backend import MediaPipeBackend
        from signora.contracts.sequence import KeypointSequence, encode_frames

        backend = MediaPipeBackend()
        extractor = backend.create()
        try:
            marks = extractor.process(_frame(0), 0)
        finally:
            extractor.close()
        if marks.points.shape != (67, 3):
            raise RuntimeError(f"sai shape {marks.points.shape}")
        path = folder / "chuyển động.mp4"
        _write_clip(folder / "nguon.mp4", "mp4v", False)
        shutil.copy(folder / "nguon.mp4", path)
        video = backend.extract_video(path, progress=lambda _d, _t: None, cancelled=lambda: False)
        self.sequence = KeypointSequence(
            extractor_version=backend.extractor_version,
            fps_nominal=video.fps_nominal,
            width=video.arrays.width,
            height=video.arrays.height,
            frames=encode_frames(video.arrays),
        )
        return f"{backend.extractor_version}, {len(video.arrays)} khung hình từ đường dẫn có dấu"

    @staticmethod
    def window(app: Any) -> str:
        from apps.desktop.backend import MediaPipeBackend
        from apps.desktop.camera import OpenCvCamera
        from apps.desktop.main_window import MainWindow

        window = MainWindow(Settings.from_env(), MediaPipeBackend(), lambda: OpenCvCamera(0))
        window.resize(1366, 768)
        for index in range(window.tabs.count()):
            window.tabs.setCurrentIndex(index)
            app.processEvents()
        image = window.grab()
        window.close()
        if image.isNull() or not window.clean:
            raise RuntimeError("cửa sổ không vẽ hoặc không đóng sạch")
        return f"nền {app.platformName()}, {image.width()}x{image.height()}"

    @staticmethod
    def clip(app: Any, folder: Path, suffix: str, codec: str, media_foundation: bool) -> str:
        from apps.desktop.player import ClipPlayer

        path = folder / f"{codec}{suffix}"
        _write_clip(path, codec, media_foundation)
        player = ClipPlayer()
        errors: list[str] = []
        player.failed.connect(errors.append)
        player.load(path.read_bytes(), "clip")
        deadline = time.monotonic() + 15
        while player.frames_shown < 5 and not errors and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.005)
        shown = player.frames_shown
        player.clear()
        if errors or shown < 5:
            raise RuntimeError(errors[0] if errors else "không ra khung hình")
        return f"phát từ bộ nhớ, {shown} khung hình"

    def api(self) -> str:
        from apps.desktop.net import ApiClient, Network, check_compatible
        from apps.desktop.stream import Failed, StreamEvent, StreamSession
        from signora.contracts.results import CLIENT_VERSION
        from signora.contracts.stream import Closed, Hello, Start

        if self.sequence is None:
            raise RuntimeError("chưa có chuỗi keypoint để gửi")
        settings, network = Settings.from_env(), Network()
        try:
            client = ApiClient(settings)
            version = network.submit(client.version()).result(30)
            extractor = self.sequence.extractor_version
            if reasons := check_compatible(version, "kp-v1", extractor):
                raise RuntimeError("; ".join(reasons))
            work = client.recognize(self.sequence, version.bundle_version)
            result = network.submit(work).result(60)
            events: list[StreamEvent] = []
            session = StreamSession(
                network,
                settings,
                Hello(
                    client_version=CLIENT_VERSION,
                    schema_version="kp-v1",
                    extractor_version=extractor,
                    expected_bundle_version=version.bundle_version,
                ),
                Start(
                    session_id="smoke",
                    fps_nominal=self.sequence.fps_nominal,
                    width=self.sequence.width,
                    height=self.sequence.height,
                ),
                events.append,
            )
            for frame in self.sequence.frames:
                session.push(frame)
            session.end()
            session.wait(30)
            network.submit(client.aclose()).result(5)
        finally:
            network.close()
        for event in events:
            if isinstance(event, Failed):
                raise event.error
        closed = [event for event in events if isinstance(event, Closed)]
        if not closed or closed[0].frames != len(self.sequence.frames):
            raise RuntimeError("phiên WebSocket không nhận đủ khung hình")
        return f"{version.bundle_version}, REST {result.status}, WS {closed[0].frames} khung hình"


@contextmanager
def _folder() -> Iterator[Path]:
    """OpenCV không ghi được tệp vào đường dẫn có dấu, nên nguồn clip nằm ở thư mục không dấu."""
    base = Path(tempfile.gettempdir())
    folder = Path(tempfile.mkdtemp(dir=base if str(base).isascii() else ensure_ascii_cwd()))
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def run_smoke(report: Path) -> int:
    from PySide6.QtWidgets import QApplication

    from apps.desktop.theme import apply_theme

    smoke = Smoke()
    info = app_dir() / "assets" / "build-info.json"
    app = QApplication(sys.argv[:1])
    apply_theme(app)
    with _folder() as folder:
        smoke.run("thư viện bị cấm", smoke.forbidden)
        smoke.run("mediapipe", lambda: smoke.mediapipe(folder))
        smoke.run("cửa sổ", lambda: smoke.window(app))
        for suffix, codec, native in CLIPS:
            smoke.run(
                f"clip {codec}{suffix}",
                partial(smoke.clip, app, folder, suffix, codec, native),
            )
        if os.environ.get("SIGNORA_API_URL"):
            smoke.run("api", smoke.api)
    ok = all(check["ok"] for check in smoke.checks)
    content = {
        "ok": ok,
        "frozen": bool(getattr(sys, "frozen", False)),
        "platform": platform.platform(),
        "executable": sys.executable,
        "cwd": os.getcwd(),
        "model": str(model_path()),
        "build": json.loads(info.read_text(encoding="utf-8")) if info.exists() else None,
        "checks": smoke.checks,
    }
    report.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if ok else 1
