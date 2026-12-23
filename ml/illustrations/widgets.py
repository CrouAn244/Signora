"""Hai mảnh giao diện dùng chung cho cửa sổ duyệt khung và duyệt ảnh AI."""

from pathlib import Path

from PySide6.QtCore import QSignalBlocker, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QMouseEvent, QPixmap, QResizeEvent
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoFrame
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

SPEED = 0.5
SEEK_TRIES = 6


class Picture(QWidget):
    """Tiêu đề + ảnh co theo ô, giữ tỉ lệ, không lật. Bấm đúp để xem lớn."""

    def __init__(self, title: str = "") -> None:
        super().__init__()
        self.title = QLabel(title)
        self.title.setWordWrap(True)
        self.view = QLabel()
        self.view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.view.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.view.setMinimumSize(QSize(120, 100))
        self.view.setStyleSheet("background: #f2f2f2; border: 1px solid #cccccc; color: #555555;")
        self.view.setWordWrap(True)
        self.pixmap = QPixmap()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.title)
        layout.addWidget(self.view, 1)

    def show_bytes(self, data: bytes) -> None:
        self.pixmap = QPixmap()
        if self.pixmap.loadFromData(data):
            self._fit()
        else:
            self.show_text("Không mở được ảnh")

    def show_text(self, text: str) -> None:
        self.pixmap = QPixmap()
        self.view.clear()
        self.view.setText(text)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fit()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self.pixmap.isNull():
            return
        dialog = QDialog(self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.setWindowTitle(self.title.text())
        large = Picture()
        large.title.hide()
        large.pixmap = self.pixmap
        QVBoxLayout(dialog).addWidget(large)
        dialog.showMaximized()

    def _fit(self) -> None:
        if not self.pixmap.isNull():
            self.view.setPixmap(
                self.pixmap.scaled(
                    self.view.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )


class ClipPlayer(QWidget):
    """Phát clip nguồn ở 0,5x, tua từng khung hình; position_ms là mốc của khung đang hiện."""

    def __init__(self) -> None:
        super().__init__()
        self._step_ms = 40
        self._target_ms: int | None = None  # chờ clip nạp xong mới tua
        self._wanted_ms: int | None = None  # khung đang tua tới
        self._tries = 0
        self._retry = QTimer(self)
        self._retry.setSingleShot(True)
        self._retry.setInterval(300)
        self._retry.timeout.connect(self._check_seek)
        self.video = QVideoWidget()
        self.video.setMinimumSize(QSize(240, 160))
        self.player = QMediaPlayer(self)
        audio = QAudioOutput(self)
        audio.setMuted(True)
        self.player.setAudioOutput(audio)
        self.player.setVideoOutput(self.video)
        self.player.setPlaybackRate(SPEED)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.sliderMoved.connect(self._on_slider)
        self.time = QLabel("0 ms")
        self.time.setMinimumWidth(70)
        self.play = QPushButton("Phát 0,5x")
        back, forward = QPushButton("Lùi 1 hình"), QPushButton("Tiến 1 hình")
        for button, action in (
            (self.play, self.toggle),
            (back, lambda: self.show_at(self.position_ms - self._step_ms)),
            (forward, lambda: self.show_at(self.position_ms + self._step_ms)),
        ):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.clicked.connect(lambda _=False, run=action: run())
        row = QHBoxLayout()
        for widget in (self.play, back, forward):
            row.addWidget(widget)
        row.addWidget(self.slider, 1)
        row.addWidget(self.time)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.video, 1)
        layout.addLayout(row)
        self.video.videoSink().videoFrameChanged.connect(self._on_frame)
        self.player.durationChanged.connect(lambda ms: self.slider.setRange(0, int(ms)))
        self.player.mediaStatusChanged.connect(self._on_status)
        self.player.playbackStateChanged.connect(self._on_state)
        self.player.errorOccurred.connect(lambda _, text: self.time.setText(f"Lỗi: {text}"))

    @property
    def position_ms(self) -> int:
        start_us = self.video.videoSink().videoFrame().startTime()
        return round(start_us / 1000) if start_us >= 0 else int(self.player.position())

    def open(self, path: Path, at_ms: int = 0) -> None:
        url = QUrl.fromLocalFile(str(path))
        if self.player.source() == url and self._target_ms is None:
            self.show_at(at_ms)
            return
        self._target_ms = at_ms  # clip chưa nạp xong thì tua sau, trong _on_status
        if self.player.source() == url:
            return
        self.player.setSource(url)
        self.player.pause()

    def close_clip(self) -> None:
        self._target_ms = self._wanted_ms = None
        self.player.stop()
        self.player.setSource(QUrl())

    def show_at(self, ms: int) -> None:
        self._wanted_ms = ms
        self._tries = SEEK_TRIES
        self._seek(ms)

    def _seek(self, ms: int) -> None:
        self.player.pause()
        # Nhắm vào giữa khung hình để sai số làm tròn không trả về khung trước.
        last = max(0, self.player.duration() - 1)
        self.player.setPosition(min(max(0, ms + self._step_ms // 2), last))
        self._retry.start()

    def _check_seek(self) -> None:
        """Lệnh tua ngay sau khi nạp clip có lúc bị Qt bỏ rơi ở hình đầu: tua lại tới khi trúng."""
        if self._wanted_ms is None or self._tries == 0:
            return
        if abs(self.position_ms - self._wanted_ms) > self._step_ms:
            self._tries -= 1
            self._seek(self._wanted_ms)

    def toggle(self) -> None:
        playing = self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        self._wanted_ms = None
        if playing:
            self.player.pause()
        else:
            self.player.play()

    def _on_slider(self, ms: int) -> None:
        self._wanted_ms = None
        self.player.setPosition(ms)

    def _on_frame(self, frame: QVideoFrame) -> None:
        if not frame.isValid():
            return
        if frame.endTime() > frame.startTime() >= 0:
            self._step_ms = max(1, round((frame.endTime() - frame.startTime()) / 1000))
        self.time.setText(f"{self.position_ms} ms")
        if not self.slider.isSliderDown():
            with QSignalBlocker(self.slider):
                self.slider.setValue(self.position_ms)

    def _on_status(self, status: QMediaPlayer.MediaStatus) -> None:
        ready = (QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.BufferedMedia)
        if self._target_ms is not None and status in ready:
            target, self._target_ms = self._target_ms, None
            self.player.setPlaybackRate(SPEED)
            self.show_at(target)

    def _on_state(self, state: QMediaPlayer.PlaybackState) -> None:
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self.play.setText("Dừng" if playing else "Phát 0,5x")
