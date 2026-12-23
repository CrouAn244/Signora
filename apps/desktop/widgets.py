"""Widget nhỏ dùng chung: nhãn, nút, nhãn phụ, bố cục xuống dòng, preview camera."""

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QLayout, QLayoutItem, QPushButton, QWidget

from apps.desktop import theme
from apps.desktop.capture import TrackedFrame
from apps.desktop.geometry import LEFT_EDGES, POSE_EDGES, RIGHT_EDGES, Letterbox
from signora.contracts.codec import LEFT_HAND_SLICE, RIGHT_HAND_SLICE


def label(text: str = "", name: str = "", *, wrap: bool = True) -> QLabel:
    """Luôn là văn bản thuần: nội dung từ API không được hiểu thành HTML."""
    widget = QLabel(text)
    widget.setObjectName(name)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(wrap)
    return widget


def named[W: QWidget](widget: W, name: str) -> W:
    widget.setObjectName(name)
    return widget


def button(text: str, action: Callable[[], object], name: str = "") -> QPushButton:
    widget = QPushButton(text)
    widget.setObjectName(name)
    widget.clicked.connect(lambda _checked=False: action())
    return widget


def set_state(widget: QWidget, **properties: object) -> None:
    for key, value in properties.items():
        widget.setProperty(key, value)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def badge_row(texts: list[str]) -> QWidget:
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(6)
    for text in texts:
        layout.addWidget(label(text, "badge", wrap=False))
    layout.addStretch()
    return row


def clear_layout(layout: QLayout) -> None:
    while (item := layout.takeAt(0)) is not None:
        if widget := item.widget():
            widget.hide()
            widget.deleteLater()
        elif inner := item.layout():
            clear_layout(inner)


class FlowLayout(QLayout):
    """Xếp thẻ từ trái sang phải, hết chỗ thì xuống dòng."""

    def __init__(self, parent: QWidget | None = None, spacing: int = 10) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self.setSpacing(spacing)
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item: QLayoutItem) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> QLayoutItem | None:
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int) -> QLayoutItem | None:
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self) -> Qt.Orientation:
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._arrange(QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._arrange(rect, apply=True)

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        return size

    def _arrange(self, rect: QRect, *, apply: bool) -> int:
        x, y, row = rect.x(), rect.y(), 0
        for item in self._items:
            size = item.sizeHint()
            if x > rect.x() and x + size.width() > rect.right() + 1:
                x, y, row = rect.x(), y + row + self.spacing(), 0
            if apply:
                item.setGeometry(QRect(x, y, size.width(), size.height()))
            x += size.width() + self.spacing()
            row = max(row, size.height())
        return int(y + row - rect.y())


class PreviewWidget(QWidget):
    """Vẽ frame camera và keypoint. Lật gương chỉ ở đây; keypoint luôn tính trên frame chưa lật."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(360, 240)
        self.mirrored = True
        self.message = "Camera đang tắt"
        self.countdown = 0
        self.recording = False
        self._image: QImage | None = None
        self._pixels: Any = None  # giữ mảng sống vì QImage chỉ mượn vùng nhớ
        self._frame: TrackedFrame | None = None

    def show_frame(self, pixels: Any, frame: TrackedFrame) -> None:
        self._pixels = pixels
        self._image = QImage(
            pixels.data, frame.width, frame.height, pixels.strides[0], QImage.Format.Format_BGR888
        )
        self._frame = frame
        self.update()

    def clear(self, message: str) -> None:
        self._image = self._pixels = self._frame = None
        self.message = message
        self.update()

    def set_overlay(self, *, countdown: int = 0, recording: bool = False) -> None:
        self.countdown, self.recording = countdown, recording
        self.update()

    def set_mirrored(self, mirrored: bool) -> None:
        self.mirrored = mirrored
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor(theme.INK))
        if self._image is None or self._frame is None:
            painter.setPen(QColor("#DCE6E9"))
            painter.drawText(
                self.rect().adjusted(24, 24, -24, -24),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self.message,
            )
        else:
            self._paint_frame(painter, self._image, self._frame)
        if self.recording:
            painter.setPen(QPen(QColor(theme.STOP), 8))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self.rect().adjusted(4, 4, -4, -4))
        if self.countdown:
            painter.fillRect(self.rect(), QColor(20, 37, 43, 130))
            font = QFont(self.font())
            font.setPixelSize(max(80, self.height() // 3))
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(QColor("white"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, str(self.countdown))
        painter.end()

    def _paint_frame(self, painter: QPainter, image: QImage, frame: TrackedFrame) -> None:
        box = Letterbox.fit(frame.width, frame.height, self.width(), self.height())
        painter.save()
        if self.mirrored:
            painter.translate(self.width(), 0)
            painter.scale(-1, 1)
        painter.drawImage(QRectF(box.left, box.top, box.width, box.height), image)
        painter.restore()
        painter.setClipRect(QRectF(box.left, box.top, box.width, box.height))
        spots = [box.map(float(p[0]), float(p[1]), mirrored=self.mirrored) for p in frame.points]
        thick = max(3.0, box.width / 200)
        for edges, colour in (
            (POSE_EDGES, theme.BODY),
            (LEFT_EDGES, theme.LEFT_HAND),
            (RIGHT_EDGES, theme.RIGHT_HAND),
        ):
            pen = QPen(QColor(colour), thick)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            for a, b in edges:
                if frame.mask[a] and frame.mask[b]:
                    painter.drawLine(QPointF(*spots[a]), QPointF(*spots[b]))
        for part, name, colour in (
            (LEFT_HAND_SLICE, "Tay trái", theme.LEFT_HAND),
            (RIGHT_HAND_SLICE, "Tay phải", theme.RIGHT_HAND),
        ):
            if frame.mask[part.start]:
                x, y = spots[part.start]
                size = painter.fontMetrics().size(0, name)
                tag = QRectF(x - size.width() / 2 - 8, y + 16, size.width() + 16, size.height() + 4)
                painter.fillRect(tag, QColor(20, 37, 43, 200))
                painter.setPen(QColor(colour))
                painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, name)
        painter.setClipping(False)
