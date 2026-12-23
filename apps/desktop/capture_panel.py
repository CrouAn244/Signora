"""Cột trái của hai tab nhận diện: preview, bật/tắt camera, điều khiển một lượt có đếm ngược."""

from enum import StrEnum
from typing import Any

from PySide6.QtCore import QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from apps.desktop.camera import CameraController, CameraState
from apps.desktop.capture import TrackedFrame
from apps.desktop.context import ApiState, AppContext
from apps.desktop.widgets import PreviewWidget, button, label

BLOCKED = (
    "Windows đang chặn camera.\n\n"
    "Mở Cài đặt > Quyền riêng tư và bảo mật > Camera, bật “Truy cập camera” và "
    "“Cho phép ứng dụng trên máy tính truy cập camera”, rồi bật lại camera ở đây."
)
CAMERA_HELP = (
    "{problem}.\n\nKiểm tra camera đã cắm, nắp che đã mở và không có ứng dụng khác "
    "(Zoom, Teams, trình duyệt) đang dùng, rồi thử lại."
)


class Turn(StrEnum):
    IDLE = "idle"
    COUNTDOWN = "countdown"
    ACTIVE = "active"
    BUSY = "busy"  # đang chờ kết quả hoặc đọc tệp


class CapturePanel(QWidget):
    turn_changed = Signal()
    started = Signal()  # hết đếm ngược, bắt đầu ghi
    finished = Signal()  # người dùng bấm Kết thúc
    aborted = Signal(str)  # huỷ hoặc mất camera; chuỗi rỗng nghĩa là người dùng tự huỷ

    def __init__(self, context: AppContext, camera: CameraController, begin: str, end: str) -> None:
        super().__init__()
        self._context = context
        self._camera = camera
        self._begin, self._end = f"{begin} (F5)", f"{end} (F5)"
        self.turn = Turn.IDLE
        self._left = 0
        self._timer = QTimer(self, interval=1000)
        self._timer.timeout.connect(self._tick)

        self.preview = PreviewWidget()
        self.preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.primary = button(self._begin, self.toggle, "primary")
        self.cancel = button("Huỷ (Esc)", self.abort)
        self.toggle_camera = button("Bật camera", self._toggle_camera)
        self.open_settings = button("Mở cài đặt camera", self._open_settings)
        self.mirror = QCheckBox("Lật gương hình xem trước")
        self.mirror.setChecked(True)
        self.mirror.toggled.connect(self.preview.set_mirrored)
        self.hint = label("", "muted")

        controls = QHBoxLayout()
        controls.addWidget(self.primary, 1)
        controls.addWidget(self.cancel)
        self.extra = QHBoxLayout()
        self.extra.addWidget(self.toggle_camera)
        self.extra.addWidget(self.open_settings)
        self.extra.addStretch()
        self.extra.addWidget(self.mirror)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(self.preview, 1)
        layout.addLayout(controls)
        layout.addLayout(self.extra)
        layout.addWidget(self.hint)

        camera.state_changed.connect(self._on_camera)
        camera.preview.connect(self._on_preview)
        context.api_changed.connect(self.refresh)
        self._on_camera(camera.state)

    def toggle(self) -> None:
        if self.turn is Turn.IDLE and self._can_start():
            self._left = self._context.settings.countdown_s
            self._set(Turn.COUNTDOWN)
            self._timer.start()
            if self._left <= 0:
                self._begin_turn()
        elif self.turn is Turn.ACTIVE:
            self._set(Turn.BUSY)
            self.finished.emit()

    def abort(self, reason: str = "") -> None:
        if self.turn is not Turn.IDLE:
            self._set(Turn.IDLE)
            self.aborted.emit(reason)

    def set_busy(self) -> None:
        self._set(Turn.BUSY)

    def set_idle(self) -> None:
        self._set(Turn.IDLE)

    def _can_start(self) -> bool:
        return self._context.ready and self._camera.state is CameraState.ON

    def _tick(self) -> None:
        self._left -= 1
        if self._left <= 0:
            self._begin_turn()
        self.refresh()

    def _begin_turn(self) -> None:
        self._set(Turn.ACTIVE)
        self.started.emit()

    def _set(self, turn: Turn) -> None:
        self.turn = turn
        if turn is not Turn.COUNTDOWN:
            self._timer.stop()
            self._left = 0
        self.refresh()
        self.turn_changed.emit()

    def refresh(self) -> None:
        active = self.turn is Turn.ACTIVE
        self.primary.setText(self._end if active else self._begin)
        name = "stop" if active else "primary"
        if self.primary.objectName() != name:
            self.primary.setObjectName(name)
            self.primary.style().unpolish(self.primary)
            self.primary.style().polish(self.primary)
        self.primary.setEnabled(active or (self.turn is Turn.IDLE and self._can_start()))
        self.cancel.setEnabled(self.turn is not Turn.IDLE)
        self.preview.set_overlay(countdown=self._left, recording=active)
        if self._context.state is ApiState.INCOMPATIBLE:
            hint = "API không cùng phiên bản với app nên nhận diện bị khoá."
        elif self._context.state is ApiState.NO_MODEL:
            hint = "API chưa nạp mô hình nên chưa nhận diện được. Tab Tra cứu vẫn dùng được."
        elif not self._context.ready:
            hint = "Chưa kết nối được API nên chưa nhận diện được."
        elif self._camera.state is not CameraState.ON:
            hint = "Bật camera để bắt đầu ra dấu."
        else:
            hint = "Đứng để camera thấy từ hông trở lên, đủ hai tay."
        self.hint.setText(hint)

    def _toggle_camera(self) -> None:
        if self._camera.state in (CameraState.OFF, CameraState.ERROR):
            self._camera.start()
        else:
            self._camera.stop()

    def _open_settings(self) -> None:
        QDesktopServices.openUrl(QUrl("ms-settings:privacy-webcam"))

    def _on_camera(self, state: CameraState) -> None:
        running = state in (CameraState.OPENING, CameraState.ON)
        self.toggle_camera.setText("Tắt camera" if running else "Bật camera")
        self.open_settings.setVisible(state is CameraState.ERROR)
        if state is CameraState.OFF:
            self.preview.clear("Camera đang tắt.\nHình chỉ xử lý trên máy này và không được lưu.")
        elif state is CameraState.OPENING:
            self.preview.clear("Đang mở camera và nạp bộ trích keypoint…")
        elif state is CameraState.ERROR:
            problem = self._camera.problem
            self.preview.clear(
                BLOCKED if self._camera.blocked else CAMERA_HELP.format(problem=problem)
            )
        if not running and self.turn in (Turn.COUNTDOWN, Turn.ACTIVE):
            self.abort("Camera dừng giữa lượt nên lượt này bị huỷ. Bật lại camera rồi làm lại.")
        self.refresh()

    def _on_preview(self, pixels: Any, frame: TrackedFrame) -> None:
        if self.isVisible():
            self.preview.show_frame(pixels, frame)
