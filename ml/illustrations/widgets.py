"""Hai mảnh giao diện dùng chung cho cửa sổ duyệt khung và duyệt ảnh AI."""

from pathlib import Path

from PySide6.QtCore import QObject, QSignalBlocker, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QMouseEvent, QPixmap, QResizeEvent
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoSink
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
RETRY_MS = 300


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


class FrameSeeker(QObject):
    """Tua và đọc mốc theo khung hình đang hiện, gốc 0 là khung hình đầu tiên của clip.

    Gốc này trùng extract_video. Thời gian của Qt tính theo cả tệp nên clip có tiếng thường lệch vài
    chục ms: hình đầu bắt đầu ở 23 ms chẳng hạn. Vì vậy phải thấy hình đầu rồi mới tua.
    """

    shown = Signal(int)  # mốc của khung vừa hiện

    def __init__(self, player: QMediaPlayer, sink: QVideoSink) -> None:
        super().__init__(player)
        self._player, self._sink = player, sink
        self._base_ms: int | None = None
        self._wanted_ms: int | None = None
        self._tries = 0
        self._play_first = self._seek_first = False  # việc chờ tới khi thấy hình đầu
        self.step_ms = 40
        self._retry = QTimer(self)
        self._retry.setSingleShot(True)
        self._retry.setInterval(RETRY_MS)
        self._retry.timeout.connect(self._check)
        sink.videoFrameChanged.connect(lambda _: self._on_frame())

    @property
    def position_ms(self) -> int | None:
        """None khi chưa có hình nào của clip này. Hỏi thẳng sink vì tín hiệu tới trễ hơn."""
        start = self._start_ms()
        if start is None:
            return None
        if self._base_ms is None:  # chưa tua hay phát lần nào nên đây đúng là hình đầu
            self._base_ms = start
        return start - self._base_ms

    def open(self, url: QUrl) -> None:
        self._base_ms = self._wanted_ms = None
        self._play_first = self._seek_first = False
        self._player.setSource(url)
        self._player.pause()  # hiện khung hình đầu

    def show_at(self, ms: int) -> None:
        """Dừng ở khung hình bắt đầu tại ms; clip chưa nạp xong thì tua sau khi nạp."""
        self._wanted_ms, self._tries = ms, SEEK_TRIES
        self._seek()

    def scrub(self, ms: int) -> None:
        self._wanted_ms = None
        if self.position_ms is not None and self._base_ms is not None:
            self._player.setPosition(ms + self._base_ms)

    def toggle(self) -> None:
        self._wanted_ms = None
        if self.position_ms is None:
            self._play_first = not self._play_first  # phát khi đã thấy hình đầu
            return
        if self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self._player.pause()
        else:
            self._player.play()

    def _start_ms(self) -> int | None:
        frame = self._sink.videoFrame()
        if not frame.isValid():
            return None
        start_us = frame.startTime()
        return round(start_us / 1000) if start_us >= 0 else int(self._player.position())

    def _seek(self) -> None:
        self._player.pause()
        if self._wanted_ms is None:
            return
        if self.position_ms is None or self._base_ms is None:
            self._seek_first = True
            return
        # Nhắm vào giữa khung hình để sai số làm tròn không trả về khung trước.
        target = max(0, self._wanted_ms) + self._base_ms + self.step_ms // 2
        self._player.setPosition(min(target, max(0, self._player.duration() - 1)))
        self._retry.start()

    def _check(self) -> None:
        """Qt có lúc bỏ rơi lệnh tua gửi ngay sau khi nạp clip: tua lại tới khi hình hiện đúng."""
        shown = self.position_ms
        if self._wanted_ms is None or self._tries == 0 or shown is None:
            return
        if abs(shown - self._wanted_ms) >= self.step_ms:
            self._tries -= 1
            self._seek()

    def _on_frame(self) -> None:
        shown, frame = self.position_ms, self._sink.videoFrame()
        if shown is None:
            return
        if frame.endTime() > frame.startTime() >= 0:
            self.step_ms = max(1, round((frame.endTime() - frame.startTime()) / 1000))
        self.shown.emit(shown)
        if self._seek_first:
            self._seek_first = False
            self._seek()
        elif self._play_first:
            self._play_first = False
            self._player.play()


class ClipPlayer(QWidget):
    """Phát clip nguồn ở 0,5x, tua từng khung hình."""

    def __init__(self) -> None:
        super().__init__()
        self.video = QVideoWidget()
        self.video.setMinimumSize(QSize(240, 160))
        self.player = QMediaPlayer(self)
        audio = QAudioOutput(self)
        audio.setMuted(True)
        self.player.setAudioOutput(audio)
        self.player.setVideoOutput(self.video)
        self.player.setPlaybackRate(SPEED)
        self.seeker = FrameSeeker(self.player, self.video.videoSink())
        self.seeker.shown.connect(self._on_shown)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.sliderMoved.connect(self.seeker.scrub)
        self.time = QLabel("0 ms")
        self.time.setMinimumWidth(70)
        self.play = QPushButton("Phát 0,5x")
        back, forward = QPushButton("Lùi 1 hình"), QPushButton("Tiến 1 hình")
        for button, action in (
            (self.play, self.seeker.toggle),
            (back, lambda: self._step(-1)),
            (forward, lambda: self._step(1)),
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
        self.player.durationChanged.connect(lambda ms: self.slider.setRange(0, int(ms)))
        self.player.playbackStateChanged.connect(self._on_state)
        self.player.errorOccurred.connect(lambda _, text: self.time.setText(f"Lỗi: {text}"))

    @property
    def position_ms(self) -> int | None:
        return self.seeker.position_ms

    def open(self, path: Path, at_ms: int = 0) -> None:
        url = QUrl.fromLocalFile(str(path))
        if self.player.source() != url:
            self.seeker.open(url)
            self.player.setPlaybackRate(SPEED)
        self.seeker.show_at(at_ms)

    def close_clip(self) -> None:
        self.player.stop()
        self.seeker.open(QUrl())

    def show_at(self, ms: int) -> None:
        self.seeker.show_at(ms)

    def _step(self, frames: int) -> None:
        if self.position_ms is not None:
            self.show_at(self.position_ms + frames * self.seeker.step_ms)

    def _on_shown(self, ms: int) -> None:
        self.time.setText(f"{ms} ms")
        if not self.slider.isSliderDown():
            with QSignalBlocker(self.slider):
                self.slider.setValue(ms)

    def _on_state(self, state: QMediaPlayer.PlaybackState) -> None:
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self.play.setText("Dừng" if playing else "Phát 0,5x")
