"""Phát một clip từ bộ nhớ bằng QtMultimedia. Không ghi clip ra đĩa."""

import time

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QRectF, QUrl, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPaintEvent
from PySide6.QtMultimedia import QMediaPlayer, QVideoFrame, QVideoSink
from PySide6.QtWidgets import QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from apps.desktop import theme
from apps.desktop.geometry import Letterbox
from apps.desktop.widgets import button

BAD_CLIP = "Không phát được clip này: tệp hỏng hoặc máy thiếu bộ giải mã."


class ImageView(QWidget):
    """Hiện một ảnh giữ nguyên tỷ lệ. Dùng cho khung hình clip và ảnh minh hoạ."""

    def __init__(self) -> None:
        super().__init__()
        self.image = QImage()
        self.setMinimumSize(240, 110)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_image(self, image: QImage) -> None:
        self.image = image
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor(theme.INK))
        if not self.image.isNull():
            size = self.image.size()
            box = Letterbox.fit(size.width(), size.height(), self.width(), self.height())
            painter.drawImage(QRectF(box.left, box.top, box.width, box.height), self.image)
        painter.end()


class ClipPlayer(QWidget):
    failed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.frames_shown = 0
        self._free_at = 0.0
        self._buffer: QBuffer | None = None
        self.view = ImageView()
        self._sink = QVideoSink(self)
        self._sink.videoFrameChanged.connect(self._on_frame)
        self.player = QMediaPlayer(self)
        # Clip ký hiệu không cần tiếng: không gắn QAudioOutput nên cũng không cần thiết bị âm thanh.
        self.player.setVideoSink(self._sink)
        self.player.setLoops(QMediaPlayer.Loops.Infinite)
        self.player.errorOccurred.connect(self._on_error)
        self.player.playbackStateChanged.connect(self._on_state)
        self.play = button("Tạm dừng", self._toggle)
        self.slow = button("Chậm một nửa", self._set_rate)
        self.slow.setCheckable(True)
        row = QHBoxLayout()
        row.addWidget(self.play)
        row.addWidget(self.slow)
        row.addStretch()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view, 1)
        layout.addLayout(row)

    def load(self, content: bytes, name: str) -> None:
        self.clear()
        self._buffer = QBuffer(self)
        self._buffer.setData(QByteArray(content))
        self._buffer.open(QIODevice.OpenModeFlag.ReadOnly)
        self.player.setSourceDevice(self._buffer, QUrl(name))
        self._set_rate()
        self.player.play()

    def clear(self) -> None:
        self.player.stop()
        self.player.setSource(QUrl())
        self.view.set_image(QImage())
        self.frames_shown = 0
        if self._buffer is not None:
            self._buffer.close()
            self._buffer.deleteLater()
            self._buffer = None

    def _on_frame(self, frame: QVideoFrame) -> None:
        # Đổi một khung 4K tốn khoảng 30 ms trên luồng UI. Bỏ khung tới trong quãng nghỉ dài bằng
        # lần đổi vừa rồi, để hàng đợi không dồn và app còn chừng nửa thời gian cho việc khác.
        started = time.perf_counter()
        if started < self._free_at:
            return
        image = frame.toImage()
        self._free_at = 2 * time.perf_counter() - started
        if not image.isNull():
            self.frames_shown += 1
            self.view.set_image(image)

    def _on_error(self, _error: object, _text: str) -> None:
        if self._buffer is not None:
            self.failed.emit(BAD_CLIP)

    def _on_state(self, state: QMediaPlayer.PlaybackState) -> None:
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self.play.setText("Tạm dừng" if playing else "Phát")

    def _toggle(self) -> None:
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def _set_rate(self) -> None:
        self.player.setPlaybackRate(0.5 if self.slow.isChecked() else 1.0)
