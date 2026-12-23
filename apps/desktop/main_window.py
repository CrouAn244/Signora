"""Cửa sổ chính: trạng thái API, ba tab, đóng app sạch."""

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import QHBoxLayout, QMainWindow, QTabWidget, QVBoxLayout, QWidget

from apps.desktop import theme
from apps.desktop.backend import KeypointBackend
from apps.desktop.camera import CameraController, CameraState, FrameSource
from apps.desktop.cards import ROLE_LABELS
from apps.desktop.config import Settings
from apps.desktop.context import ApiState, AppContext
from apps.desktop.lookup_tab import LookupTab
from apps.desktop.sequence_tab import SequenceTab
from apps.desktop.widgets import button, label, named, set_state
from apps.desktop.word_tab import WordTab

STATUS = {
    ApiState.CHECKING: ("Đang kiểm tra API", "wait"),
    ApiState.READY: ("API sẵn sàng", "ok"),
    ApiState.OFFLINE: ("Chưa có API", "bad"),
    ApiState.NO_MODEL: ("API chưa có mô hình", "wait"),
    ApiState.INCOMPATIBLE: ("API không tương thích", "bad"),
}


class MainWindow(QMainWindow):
    def __init__(
        self,
        settings: Settings,
        backend: KeypointBackend,
        open_camera: Callable[[], FrameSource],
    ) -> None:
        super().__init__()
        self.setWindowTitle("Signora")
        self.setStyleSheet(theme.STYLE)
        self.setMinimumSize(1120, 680)
        self.clean = True
        self._resume_camera = False
        self.context = AppContext(settings, backend, self)
        self.camera = CameraController(backend, open_camera, settings.camera_stall_s, self)

        self.status = label("", "status", wrap=False)
        self.bundle = label("", "muted", wrap=False)
        self.role = label("", "badge", wrap=False)
        self.check = button("Kiểm tra lại", self.context.check_api, "small")
        header = QHBoxLayout()
        header.setContentsMargins(20, 10, 20, 4)
        header.setSpacing(12)
        header.addWidget(label("Signora", "brand", wrap=False))
        header.addStretch()
        for widget in (self.bundle, self.role, self.status, self.check):
            header.addWidget(widget)
        self.banner = label("", "banner")

        self.word = WordTab(self.context, self.camera)
        self.sequence = SequenceTab(self.context, self.camera)
        self.lookup = LookupTab(self.context)
        self.tabs = QTabWidget(documentMode=True)
        self.tabs.tabBar().setDrawBase(False)
        for tab, name in (
            (self.word, "Một từ"),
            (self.sequence, "Chuỗi ký hiệu"),
            (self.lookup, "Tra cứu"),
        ):
            self.tabs.addTab(tab, name)
        self._active: WordTab | SequenceTab | LookupTab = self.word
        self.tabs.currentChanged.connect(self._on_tab)

        body = named(QWidget(), "page")
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(header)
        layout.addWidget(self.banner)
        layout.addWidget(self.tabs, 1)
        self.setCentralWidget(body)

        QShortcut(QKeySequence(Qt.Key.Key_F5), self, self._toggle_turn)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self._cancel_turn)
        self.context.api_changed.connect(self._on_api)
        self._on_api()
        self.context.check_api()

    def _on_api(self) -> None:
        text, state = STATUS[self.context.state]
        self.status.setText(text)
        set_state(self.status, state=state)
        version = self.context.version
        self.bundle.setVisible(version is not None)
        role = ROLE_LABELS[version.model_role] if version else ""
        self.role.setText(role)
        self.role.setVisible(bool(role))
        if version:
            self.bundle.setText(
                f"Mô hình {version.bundle_version}, nhận diện {version.vocabulary_size} từ"
            )
        self.banner.setText(self.context.problem)
        self.banner.setVisible(bool(self.context.problem))
        self.check.setVisible(self.context.state is not ApiState.READY)
        self.check.setEnabled(self.context.state is not ApiState.CHECKING)

    def _on_tab(self, index: int) -> None:
        self._active.leave()
        self._active = (self.word, self.sequence, self.lookup)[index]
        # Tab Tra cứu không cần camera: tắt để đỡ tải máy và đèn camera không sáng vô cớ.
        if self._active is self.lookup:
            self._resume_camera = self.camera.state in (CameraState.OPENING, CameraState.ON)
            self.camera.stop()
        elif self._resume_camera:
            self._resume_camera = False
            self.camera.start()

    def _toggle_turn(self) -> None:
        if not isinstance(self._active, LookupTab):
            self._active.panel.toggle()

    def _cancel_turn(self) -> None:
        if not isinstance(self._active, LookupTab):
            self._active.panel.abort()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.word.leave()
        self.sequence.shutdown()
        self.lookup.shutdown()
        stopped = [self.word.shutdown(), self.camera.shutdown()]
        self.context.close()
        self.clean = all(stopped)
        event.accept()
