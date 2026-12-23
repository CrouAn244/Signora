"""Điểm vào của app: mở cửa sổ, hoặc tự kiểm với --smoke <tệp báo cáo.json>."""

import argparse
import faulthandler
import os
import sys
import threading
import traceback
from pathlib import Path
from types import TracebackType
from typing import IO

from apps.desktop.config import Settings, ensure_ascii_cwd

MAX_LOG_BYTES = 1_000_000


def open_log() -> IO[str] | None:
    """Nhật ký lỗi. Chỉ ghi vết lỗi; không ghi hình, keypoint hay nội dung hội thoại."""
    folder = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Signora"
    path = folder / "loi.log"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        too_big = path.exists() and path.stat().st_size > MAX_LOG_BYTES
        return path.open("w" if too_big else "a", encoding="utf-8", buffering=1)
    except OSError:
        return None


def install_error_log() -> None:
    log = open_log()
    if log is None:
        return
    faulthandler.enable(log)

    def report(
        kind: type[BaseException], error: BaseException, trace: TracebackType | None
    ) -> None:
        traceback.print_exception(kind, error, trace, file=log)
        if sys.stderr is not None:
            traceback.print_exception(kind, error, trace)

    def report_thread(args: threading.ExceptHookArgs) -> None:
        if args.exc_value is not None:
            report(args.exc_type, args.exc_value, args.exc_traceback)

    sys.excepthook = report
    threading.excepthook = report_thread


def run_app(settings: Settings) -> int:
    from PySide6.QtWidgets import QApplication, QMessageBox

    from apps.desktop.backend import MediaPipeBackend
    from apps.desktop.camera import OpenCvCamera
    from apps.desktop.main_window import MainWindow
    from apps.desktop.theme import apply_theme

    app = QApplication(sys.argv[:1])
    apply_theme(app)
    app.setApplicationName("Signora")
    try:
        window = MainWindow(
            settings, MediaPipeBackend(), lambda: OpenCvCamera(settings.camera_index)
        )
    except Exception as error:
        QMessageBox.critical(None, "Signora", f"Không khởi động được app: {error}")
        raise
    window.showMaximized()
    code = int(app.exec())
    if not window.clean:
        # Driver camera treo thì luồng không dừng được: thoát thẳng thay vì để tiến trình mồ côi.
        os._exit(code)
    return code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="Signora", description=__doc__)
    parser.add_argument("--smoke", type=Path, metavar="JSON", help="tự kiểm rồi ghi báo cáo")
    parser.add_argument("--api", help="địa chỉ API, mặc định SIGNORA_API_URL hoặc 127.0.0.1:8000")
    args = parser.parse_args(argv)
    report = args.smoke.resolve() if args.smoke else None  # trước khi đổi cwd
    ensure_ascii_cwd()
    install_error_log()
    if args.api:
        os.environ["SIGNORA_API_URL"] = args.api
    if report is not None:
        from apps.desktop.smoke import run_smoke

        return run_smoke(report)
    return run_app(Settings.from_env())


if __name__ == "__main__":
    raise SystemExit(main())
