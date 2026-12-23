"""Chi tiết một ký hiệu tra được: biến thể, clip, minh hoạ từng bước, nguồn và quyền."""

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QStackedWidget, QVBoxLayout, QWidget

from apps.desktop import theme
from apps.desktop.context import AppContext, NetTask
from apps.desktop.net import ClientError
from apps.desktop.player import ClipPlayer, ImageView
from apps.desktop.widgets import button, label
from signora.contracts.lookup import Entry, IllustrationSet, Match

AI_NOTE = "Ảnh minh hoạ do AI sinh, nhóm đã đối chiếu với video gốc, chưa kiểm chứng chuyên gia"
NO_CLIP = "Ký hiệu này chưa có clip được phép phát. Thông tin tra cứu vẫn hiện bên dưới."
STEPS_DROPPED = "Đã bỏ cả bộ ảnh minh hoạ ({reason}). Tra lại để thử lần nữa."
NO_REGION = "nguồn không ghi vùng"


def variant_name(index: int, entry: Entry, label_vi: str) -> str:
    """Nhãn của clip chỉ ghi khi khác nhãn chung của thẻ, ví dụ hai nghĩa của cùng một chữ."""
    sense = "" if entry.label_vi == label_vi else f"{entry.label_vi}, "
    return f"Biến thể {index + 1}: {sense}{entry.region or NO_REGION}"


class VariantBox(QComboBox):
    """Kiểu chữ riêng làm mất mũi tên gốc của QComboBox nên tự vẽ lại."""

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        if self.count() > 1:
            painter = QPainter(self)
            painter.setPen(QPen(QColor(theme.INK), 2))
            x, y = self.width() - 20, self.height() // 2
            painter.drawPolyline([QPoint(x - 6, y - 3), QPoint(x, y + 3), QPoint(x + 6, y - 3)])
            painter.end()


class StepsView(QWidget):
    """Từng bước minh hoạ; ảnh tải khi cần và giữ lại cho bộ đang xem.

    Một ảnh hỏng thì bỏ cả bộ: động tác thiếu bước dễ bị hiểu thành ký hiệu khác.
    """

    failed = Signal(str)

    def __init__(self, context: AppContext) -> None:
        super().__init__()
        self._context = context
        self._set: IllustrationSet | None = None
        self._index = 0
        self._images: dict[str, QImage] = {}
        self._task: NetTask | None = None
        self.view = ImageView()
        self.counter = label("", "title", wrap=False)
        self.text = label("")
        self.back = button("Bước trước", lambda: self._go(-1))
        self.next = button("Bước sau", lambda: self._go(1))
        row = QHBoxLayout()
        row.addWidget(self.back)
        row.addWidget(self.next)
        row.addWidget(self.counter)
        row.addStretch()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view, 1)
        layout.addWidget(self.text)
        layout.addLayout(row)
        layout.addWidget(label(AI_NOTE, "aiNote"))

    @property
    def available(self) -> bool:
        return self._set is not None

    def load(self, illustrations: IllustrationSet | None) -> None:
        self._cancel()
        self._images.clear()
        self.view.set_image(QImage())
        self._set, self._index = illustrations, 0
        if illustrations:
            self._show()

    def _cancel(self) -> None:
        if self._task:
            self._task.cancel()
            self._task = None

    def _go(self, change: int) -> None:
        self._index += change
        self._show()

    def _show(self) -> None:
        assert self._set is not None
        self._cancel()
        step = self._set.steps[self._index]
        self.counter.setText(f"Bước {step.step_index}/{step.step_count}")
        self.text.setText(step.description_vi)
        self.back.setEnabled(self._index > 0)
        self.next.setEnabled(self._index + 1 < len(self._set.steps))
        cached = self._images.get(step.image_url)
        self.view.set_image(cached or QImage())
        if cached is None:
            self._task = self._context.run(self._context.client.media(step.image_url))
            self._task.done.connect(lambda data, url=step.image_url: self._on_image(url, data))
            self._task.failed.connect(lambda error: self._drop(error.message))

    def _on_image(self, url: str, data: bytes) -> None:
        self._task = None
        image = QImage.fromData(data)
        if image.isNull():
            self._drop("tệp ảnh hỏng")
            return
        self._images[url] = image
        self.view.set_image(image)

    def _drop(self, reason: str) -> None:
        self.load(None)
        self.failed.emit(reason.rstrip("."))


class EntryView(QWidget):
    def __init__(self, context: AppContext) -> None:
        super().__init__()
        self._context = context
        self._task: NetTask | None = None
        self._variants: list[Entry] = []
        self.entry: Entry | None = None
        self._no_clip = NO_CLIP  # câu hiện khi không còn gì để phát

        self.word = label("", "entryWord")
        self.origin = label("", "muted")
        self.variants = VariantBox()
        self.variants.currentIndexChanged.connect(self._on_variant)
        self.show_clip = button("Clip", lambda: self._switch(self.player))
        self.show_steps = button("Minh hoạ từng bước", lambda: self._switch(self.steps))
        for toggle in (self.show_clip, self.show_steps):
            toggle.setCheckable(True)
        self.player = ClipPlayer()
        self.player.failed.connect(self._on_clip_failed)
        self.steps = StepsView(context)
        self.steps.failed.connect(self._on_steps_failed)
        self.steps_problem = label("", "error")
        self.message = label("", "muted")
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.media = QStackedWidget()
        for page in (self.message, self.player, self.steps):
            self.media.addWidget(page)
        self.source = label("")
        self.rights = label("")

        top = QHBoxLayout()
        top.addWidget(self.variants, 1)
        top.addWidget(self.show_clip)
        top.addWidget(self.show_steps)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(self.word)
        layout.addWidget(self.origin)
        layout.addLayout(top)
        layout.addWidget(self.media, 1)
        layout.addWidget(self.steps_problem)
        layout.addWidget(self.source)
        layout.addWidget(self.rights)

    def show_match(self, match: Match, origin: str) -> None:
        self.word.setText(match.label_vi)
        self.origin.setText(origin)
        self._variants = list(match.variants)
        self.variants.blockSignals(True)
        self.variants.clear()
        names = [variant_name(i, e, match.label_vi) for i, e in enumerate(self._variants)]
        self.variants.addItems(names)
        self.variants.blockSignals(False)
        self.variants.setEnabled(len(self._variants) > 1)
        self._on_variant(0)

    def clear(self) -> None:
        self._stop()
        self.steps.load(None)
        self.entry = None

    def _stop(self) -> None:
        if self._task:
            self._task.cancel()
            self._task = None
        self.player.clear()

    def _on_variant(self, index: int) -> None:
        if not 0 <= index < len(self._variants):
            return
        self._stop()
        entry = self.entry = self._variants[index]
        self.source.setText(f"Nguồn: {entry.attribution}")
        self.rights.setText(f"Quyền sử dụng: {entry.rights_status}")
        self._no_clip = NO_CLIP
        self.steps_problem.hide()
        self.steps.load(entry.illustrations)
        self.show_steps.setVisible(entry.illustrations is not None)
        self.show_clip.setVisible(entry.video_url is not None)
        if entry.video_url:
            self._say("Đang tải clip…")
            self._mark(self.show_clip)
            self._task = self._context.run(self._context.client.media(entry.video_url))
            self._task.done.connect(self._on_clip)
            self._task.failed.connect(self._on_clip_error)
        elif entry.illustrations:
            self._switch(self.steps)
        else:
            self._say(self._no_clip)

    def _on_clip(self, content: bytes) -> None:
        self._task = None
        self.player.load(content, "clip")
        if not self.show_steps.isChecked():
            self._switch(self.player)

    def _on_clip_error(self, error: ClientError) -> None:
        self._task = None
        self._on_clip_failed(f"Không tải được clip. {error.message}")

    def _on_clip_failed(self, reason: str) -> None:
        """Clip hỏng thì chuyển sang minh hoạ nếu có, còn không thì chỉ hiện metadata."""
        self.player.clear()
        self.show_clip.hide()
        self._no_clip = reason
        if self.steps.available:
            self._switch(self.steps)
        else:
            self._say(reason)

    def _on_steps_failed(self, reason: str) -> None:
        """Bộ ảnh hỏng sau lúc tra thì quay về clip, không có clip thì chỉ hiện metadata."""
        self.steps_problem.setText(STEPS_DROPPED.format(reason=reason))
        self.steps_problem.show()
        self.show_steps.hide()
        if self.show_clip.isHidden():
            self._say(self._no_clip)
        else:
            self._switch(self.player)

    def _switch(self, page: QWidget) -> None:
        if page is self.player and self._task is not None:
            self._mark(self.show_clip)
            self._say("Đang tải clip…")
            return
        self.media.setCurrentWidget(page)
        self._mark(self.show_clip if page is self.player else self.show_steps)

    def _say(self, text: str) -> None:
        self.message.setText(text)
        self.media.setCurrentWidget(self.message)

    def _mark(self, active: QWidget) -> None:
        for toggle in (self.show_clip, self.show_steps):
            toggle.setChecked(toggle is active)
