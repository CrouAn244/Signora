"""Tab Một từ: ghi một lượt từ camera hoặc đọc tệp video, gửi REST, chọn và xác nhận kết quả."""

from functools import partial
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from apps.desktop.camera import CameraController
from apps.desktop.capture import TrackedFrame, TurnRecorder
from apps.desktop.capture_panel import CapturePanel, Turn
from apps.desktop.cards import WordCard, describe, format_score
from apps.desktop.context import AppContext, NetTask
from apps.desktop.files import FileThread
from apps.desktop.net import ClientError
from apps.desktop.sentence import raw_chain
from apps.desktop.widgets import badge_row, button, clear_layout, label, named
from signora.contracts.results import SegmentResult, SegmentStatus
from signora.contracts.sequence import KeypointSequence

VIDEO_FILTER = "Video (*.mp4 *.webm *.mov *.avi *.mkv)"
TOO_LONG = "Lượt quá dài (tối đa 900 khung hình, khoảng 30 giây) nên đã dừng. Hãy làm lại."


class WordTab(QWidget):
    def __init__(self, context: AppContext, camera: CameraController) -> None:
        super().__init__()
        self.setObjectName("page")
        self._context = context
        self._camera = camera
        self._recorder: TurnRecorder | None = None
        self._sequence: KeypointSequence | None = None  # giữ để gửi lại khi lỗi mạng
        self._task: NetTask | None = None
        self._file: FileThread | None = None
        self._old_files: list[FileThread] = []
        self.card: WordCard | None = None
        self.confirmed: list[str] = []

        self.panel = CapturePanel(context, camera, "Bắt đầu", "Kết thúc")
        self.open_file = button("Chọn video…", self.pick_file)
        self.panel.extra.insertWidget(2, self.open_file)
        self.panel.turn_changed.connect(self._refresh)
        self.panel.started.connect(self._on_started)
        self.panel.finished.connect(self._on_finished)
        self.panel.aborted.connect(self._on_aborted)
        camera.tracked.connect(self._on_tracked)
        context.api_changed.connect(self._refresh)

        self.stack = QStackedWidget()
        self.empty = label(
            "Chưa có kết quả.\n\n1. Bật camera.\n2. Bấm Bắt đầu, chờ đếm ngược rồi ra dấu một từ.\n"
            "3. Bấm Kết thúc.\n\nHoặc chọn một tệp video có sẵn.",
            "muted",
        )
        self.empty.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.busy, self.busy_text, self.progress = self._build_busy()
        self.error, self.error_text, self.retry = self._build_error()
        self.result = QWidget()
        self._result = QVBoxLayout(self.result)
        self._result.setContentsMargins(0, 0, 0, 0)
        for page in (self.empty, self.busy, self.error, self.result):
            self.stack.addWidget(page)

        self.words = label("", "chain")
        self.undo = button("Bỏ từ cuối", self._undo, "small")
        panel = named(QFrame(), "panel")
        right = QVBoxLayout(panel)
        right.setContentsMargins(22, 18, 22, 18)
        right.addWidget(label("Kết quả nhận diện", "title"))
        right.addWidget(self.stack, 1)
        right.addWidget(label("Từ đã xác nhận", "title"))
        row = QHBoxLayout()
        row.addWidget(self.words, 1)
        row.addWidget(self.undo)
        right.addLayout(row)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(18)
        layout.addWidget(self.panel, 11)
        layout.addWidget(panel, 9)
        self._refresh()

    def _build_busy(self) -> tuple[QWidget, QLabel, QProgressBar]:
        page, text, bar = QWidget(), label("", "title"), QProgressBar(textVisible=False)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 12, 0, 0)
        layout.addWidget(text)
        layout.addWidget(bar)
        layout.addStretch()
        return page, text, bar

    def _build_error(self) -> tuple[QWidget, QLabel, QPushButton]:
        page, text = QWidget(), label("", "error")
        retry = button("Gửi lại lượt vừa rồi", self._resend, "primary")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 12, 0, 0)
        layout.addWidget(text)
        layout.addWidget(retry, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addStretch()
        return page, text, retry

    # Lượt từ camera

    def _on_started(self) -> None:
        self._drop_work()
        self._recorder = TurnRecorder(0, 0, self._camera.fps)
        self._show_busy("Đang ghi. Ra dấu một từ rồi bấm Kết thúc.")

    def _on_tracked(self, frame: TrackedFrame) -> None:
        if self._recorder is None:
            return
        self._recorder.width, self._recorder.height = frame.width, frame.height
        if not self._recorder.add(frame):
            self._recorder = None
            self.panel.set_idle()
            self._show_error(TOO_LONG)

    def _on_finished(self) -> None:
        recorder, self._recorder = self._recorder, None
        if recorder is None or not recorder.frames:
            self.panel.set_idle()
            self._show_error("Chưa ghi được khung hình nào. Hãy làm lại.")
            return
        self._send(recorder.build(self._context.backend.extractor_version))

    def _on_aborted(self, reason: str) -> None:
        self._drop_work()
        if reason:
            self._show_error(reason)
        else:
            self._show_page(self.empty)

    # Lượt từ tệp

    def pick_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Chọn video một ký hiệu", "", VIDEO_FILTER)
        if path:
            self.recognize_file(Path(path))

    def recognize_file(self, path: Path) -> None:
        if self.panel.turn is not Turn.IDLE or not self._context.ready:
            return
        self._drop_work()
        self.panel.set_busy()
        self._show_busy(f"Đang trích keypoint từ {path.name}")
        self._file = FileThread(self._context.backend, path)
        self._file.progress.connect(self._on_progress)
        self._file.extracted.connect(self._on_extracted)
        self._file.failed.connect(self._on_file_failed)
        self._file.finished.connect(self._on_file_finished)
        self._file.start()

    def _on_progress(self, done: int, total: int) -> None:
        if self.sender() is self._file:
            self.progress.setRange(0, total)
            self.progress.setValue(min(done, total))

    def _on_extracted(self, sequence: KeypointSequence) -> None:
        if self.sender() is self._file:
            self._send(sequence)

    def _on_file_failed(self, message: str) -> None:
        if self.sender() is self._file:
            self.panel.set_idle()
            self._show_error(message)

    def _on_file_finished(self) -> None:
        thread = self.sender()
        thread.wait()
        if thread in self._old_files:
            self._old_files.remove(thread)
        elif thread is self._file:
            self._file = None

    # Gửi và hiển thị

    def _send(self, sequence: KeypointSequence) -> None:
        version = self._context.version
        self._sequence = sequence
        if version is None:
            self.panel.set_idle()
            self._show_error("Mất kết nối API trước khi gửi.")
            return
        self.panel.set_busy()
        self._show_busy("Đang nhận diện…")
        self._task = self._context.run(
            self._context.client.recognize(sequence, version.bundle_version)
        )
        self._task.done.connect(self._on_result)
        self._task.failed.connect(self._on_net_failed)

    def _resend(self) -> None:
        if self._sequence is not None and self.panel.turn is Turn.IDLE:
            self._send(self._sequence)

    def _on_result(self, result: SegmentResult) -> None:
        self._task = None
        self._sequence = None
        self.panel.set_idle()
        self.card = WordCard.from_result(0, result)
        self._show_card()

    def _on_net_failed(self, error: ClientError) -> None:
        self._task = None
        self.panel.set_idle()
        self._context.report(error)
        self._show_error(error.message)

    def _show_card(self) -> None:
        layout = self._result
        clear_layout(layout)
        card = self.card
        if card is None:
            self._show_page(self.empty)
            return
        layout.addWidget(label(card.word or "?", "word"))
        if card.chosen:
            note = format_score(card.chosen.score) + (", bạn đã chọn" if card.by_user else "")
        elif card.result.status is SegmentStatus.INVALID_INPUT:
            reason = card.result.reason or "đoạn không dùng được"
            note = f"Không nhận được: {reason}. Hãy làm lại."
        else:
            note = "Mô hình chưa chắc. Chọn từ đúng bên dưới, hoặc làm lại."
        layout.addWidget(label(note, "score"))
        if card.badges:
            layout.addWidget(badge_row(card.badges))
        if card.candidates:
            layout.addSpacing(10)
            layout.addWidget(label("Ba từ gần nhất", "title"))
        for candidate in card.candidates:
            action = partial(self._choose, candidate.label_id)
            choice = button(describe(candidate), action, "choice")
            choice.setCheckable(True)
            choice.setChecked(card.chosen == candidate)
            layout.addWidget(choice)
        layout.addStretch()
        actions = QHBoxLayout()
        accept = button("Xác nhận từ này", self.confirm, "primary")
        accept.setEnabled(card.word is not None)
        actions.addWidget(accept)
        actions.addWidget(button("Xoá kết quả", self.discard))
        actions.addStretch()
        layout.addLayout(actions)
        self._show_page(self.result)

    def _choose(self, label_id: int) -> None:
        if self.card:
            self.card = self.card.choose(label_id)
            self._show_card()

    def confirm(self) -> None:
        if self.card and self.card.word:
            self.confirmed.append(self.card.word)
            self.discard()

    def discard(self) -> None:
        self.card = None
        self._show_page(self.empty)

    def _undo(self) -> None:
        del self.confirmed[-1:]
        self._refresh()

    def _show_busy(self, text: str) -> None:
        self.busy_text.setText(text)
        self.progress.setRange(0, 0)
        self._show_page(self.busy)

    def _show_error(self, text: str) -> None:
        self.error_text.setText(text)
        self._show_page(self.error)

    def _show_page(self, page: QWidget) -> None:
        if page is not self.result:
            self.card = None
        self.stack.setCurrentWidget(page)
        self._refresh()

    def _refresh(self) -> None:
        self.words.setText(raw_chain(self.confirmed) or "Chưa có từ nào.")
        self.undo.setVisible(bool(self.confirmed))
        idle = self.panel.turn is Turn.IDLE
        self.open_file.setEnabled(idle and self._context.ready)
        self.retry.setVisible(self._sequence is not None)
        self.retry.setEnabled(self._context.ready)

    def _drop_work(self) -> None:
        """Bỏ mọi việc đang chạy; kết quả về sau lúc này không được hiển thị."""
        self._recorder = None
        self._sequence = None
        if self._task:
            self._task.cancel()
            self._task = None
        if self._file:
            self._file.cancel()
            self._old_files.append(self._file)
            self._file = None

    def leave(self) -> None:
        self.panel.abort()

    def shutdown(self, timeout_ms: int = 5000) -> bool:
        self._drop_work()
        return all([thread.wait(timeout_ms) for thread in list(self._old_files)])
