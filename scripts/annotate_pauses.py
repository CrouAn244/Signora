"""Gán mốc bắt đầu/kết thúc ký hiệu trên video tự quay (SN-029).

python -m scripts.annotate_pauses --videos <thư mục video> --csv <tệp mốc.csv>

Mốc là thời gian trình chiếu của khung hình đang hiện (ms), không phải giờ lúc bấm phím.
"""

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt, QUrl
from PySide6.QtGui import QCloseEvent, QKeySequence, QShortcut
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoFrame
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ml.sequences.annotations import (
    SPLITS,
    Annotation,
    AnnotationError,
    ClipInfo,
    Marker,
    read_annotations,
    save_annotation,
)

VIDEO_SUFFIXES = {".mp4", ".webm", ".mov", ".mkv", ".avi"}
SKIP_MS = 1000


def clock(ms: int) -> str:
    return f"{ms // 60_000:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"


class AnnotateWindow(QMainWindow):
    def __init__(self, videos: Path, csv_path: Path) -> None:
        super().__init__()
        self._videos, self._csv = videos, csv_path
        self._clip_id = ""
        self._marker = Marker(Annotation(ClipInfo("-", "-", "-", SPLITS[0], "-")))
        self._dirty = False
        self._loaded_as = ""  # người gán của bản đang mở
        self._step_ms = 33
        self.setWindowTitle("Signora: gán mốc nghỉ")
        self.resize(1200, 760)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.video = QVideoWidget()
        self.player = QMediaPlayer(self)
        self._audio = QAudioOutput(self)
        self._audio.setMuted(True)
        self.player.setAudioOutput(self._audio)
        self.player.setVideoOutput(self.video)
        self.video.videoSink().videoFrameChanged.connect(self._on_frame)
        self.player.durationChanged.connect(lambda ms: self.slider.setRange(0, int(ms)))
        self.player.playbackStateChanged.connect(self._on_state)
        self.player.errorOccurred.connect(lambda _, text: self._say(f"Không phát được: {text}"))

        self.clips = QListWidget()
        names = [p.name for p in videos.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES]
        self.clips.addItems(sorted(names))
        self.clips.currentTextChanged.connect(self._on_clip_selected)

        self.person, self.session, self.annotator = QLineEdit(), QLineEdit(), QLineEdit()
        self.person.setPlaceholderText("mã, ví dụ p1 (không ghi tên thật)")
        self.session.setPlaceholderText("ví dụ 2026-12-26-a")
        self.split = QComboBox()
        self.split.addItems(list(SPLITS))
        self.person.textEdited.connect(self._on_info_edited)
        self.session.textEdited.connect(self._on_info_edited)
        self.annotator.editingFinished.connect(self._on_annotator_changed)
        self.split.activated.connect(self._on_info_edited)
        form = QFormLayout()
        form.addRow("Người quay", self.person)
        form.addRow("Buổi quay", self.session)
        form.addRow("Split", self.split)
        form.addRow("Người gán", self.annotator)

        self.slider.sliderMoved.connect(self.player.setPosition)
        self.time = QLabel(clock(0))
        self.pending = QLabel("")
        self.status = QLabel("Chọn một clip ở danh sách bên trái.")
        self.status.setWordWrap(True)

        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Bắt đầu (ms)", "Kết thúc (ms)"])
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.cellChanged.connect(self._on_cell_edited)
        self.table.cellClicked.connect(self._on_cell_clicked)

        self.play = QPushButton("Phát (Space)")
        buttons = QHBoxLayout()
        for button, action in (
            (self.play, self.toggle),
            (QPushButton("Bắt đầu (S)"), self.mark_start),
            (QPushButton("Kết thúc (E)"), self.mark_end),
            (QPushButton("Xoá mốc (Del)"), self.delete_mark),
            (QPushButton("Lưu (Ctrl+S)"), self.save),
        ):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.clicked.connect(lambda _=False, run=action: run())
            buttons.addWidget(button)
        for keys, action in (
            ("Space", self.toggle),
            ("S", self.mark_start),
            ("E", self.mark_end),
            ("Delete", self.delete_mark),
            ("Ctrl+S", self.save),
            ("Left", lambda: self.step(-self._step_ms)),
            ("Right", lambda: self.step(self._step_ms)),
            ("Shift+Left", lambda: self.step(-SKIP_MS)),
            ("Shift+Right", lambda: self.step(SKIP_MS)),
        ):
            # Ô đang gõ chữ tự giữ phím của nó nên không kích hoạt phím tắt.
            QShortcut(QKeySequence(keys), self).activated.connect(action)
        self.video.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        middle = QVBoxLayout()
        middle.addWidget(self.video, 1)
        seek = QHBoxLayout()
        seek.addWidget(self.slider, 1)
        seek.addWidget(self.time)
        middle.addLayout(seek)
        middle.addLayout(buttons)
        middle.addWidget(self.status)
        right = QVBoxLayout()
        right.addLayout(form)
        right.addWidget(self.pending)
        right.addWidget(self.table, 1)
        layout = QHBoxLayout()
        layout.addWidget(self.clips, 1)
        layout.addLayout(middle, 4)
        layout.addLayout(right, 2)
        root = QWidget()
        root.setLayout(layout)
        self.setCentralWidget(root)

    # --- phát ------------------------------------------------------------------------------

    @property
    def position_ms(self) -> int:
        """Mốc trình chiếu của khung hình đang hiện. Hỏi thẳng sink vì tín hiệu tới trễ hơn."""
        start_us: int = self.video.videoSink().videoFrame().startTime()
        return round(start_us / 1000) if start_us >= 0 else int(self.player.position())

    def _on_frame(self, frame: QVideoFrame) -> None:
        if not frame.isValid():
            return
        start_us = frame.startTime()
        if frame.endTime() > start_us >= 0:
            self._step_ms = max(1, round((frame.endTime() - start_us) / 1000))
        shown = self.position_ms
        self.time.setText(clock(shown))
        if not self.slider.isSliderDown():
            self.slider.setValue(shown)

    def _on_state(self, state: QMediaPlayer.PlaybackState) -> None:
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self.play.setText("Dừng (Space)" if playing else "Phát (Space)")

    def toggle(self) -> None:
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def step(self, delta_ms: int) -> None:
        self._show(self.position_ms + delta_ms)

    def _show(self, frame_ms: int) -> None:
        """Dừng ở khung hình bắt đầu tại frame_ms."""
        self.player.pause()
        # Nhắm vào giữa khung hình để sai số làm tròn không trả về khung trước.
        target = frame_ms + self._step_ms // 2
        self.player.setPosition(min(max(0, target), max(0, self.player.duration() - 1)))

    # --- clip ------------------------------------------------------------------------------

    def _on_clip_selected(self, name: str) -> None:
        if not name or name == self._clip_id:
            return
        if not self._may_leave():
            with QSignalBlocker(self.clips):
                items = self.clips.findItems(self._clip_id, Qt.MatchFlag.MatchExactly)
                self.clips.setCurrentItem(items[0] if items else None)
            return
        self.open_clip(name)

    def open_clip(self, name: str) -> None:
        self._clip_id = name
        saved = self._saved(name)
        if saved is not None:
            self.person.setText(saved.info.person)
            self.session.setText(saved.info.session)
            self.split.setCurrentText(saved.info.split)
            self.annotator.setText(saved.info.annotator)
        self._loaded_as = self.annotator.text().strip()
        placeholder = ClipInfo(name, "-", "-", SPLITS[0], "-")
        self._marker = Marker(Annotation(placeholder, list(saved.marks) if saved else []))
        self._dirty = False
        self.player.setSource(QUrl.fromLocalFile(str(self._videos / name)))
        self.player.pause()  # hiện khung hình đầu
        self._refresh()
        self._say(f"{name}: {len(self._marker.annotation.marks)} mốc đã lưu")
        self.video.setFocus()

    def _saved(self, name: str) -> Annotation | None:
        """Bản gán của người đang gõ tên; chưa gõ thì lấy bản đầu tiên có sẵn."""
        found = {who: a for (clip, who), a in read_annotations(self._csv).items() if clip == name}
        annotator = self.annotator.text().strip()
        return found.get(annotator) if annotator else next(iter(found.values()), None)

    def _on_info_edited(self, *_: object) -> None:
        # Điền sẵn thông tin khi chưa gán gì thì không có gì để mất.
        if self._marker.annotation.marks or self._saved(self._clip_id):
            self._touch()

    def _on_annotator_changed(self) -> None:
        name = self.annotator.text().strip()
        if self._clip_id and name != self._loaded_as and self._saved(self._clip_id):
            if self._dirty or self._marker.pending_ms is not None:
                self._say(f"{name} đã có bản gán cho clip này; lưu hoặc bỏ thay đổi trước đã.")
            else:
                self.open_clip(self._clip_id)

    def _may_leave(self) -> bool:
        if not self._dirty and self._marker.pending_ms is None:
            return True
        box = QMessageBox.StandardButton
        answer = QMessageBox.question(
            self,
            "Chưa lưu",
            f"{self._clip_id} có thay đổi chưa lưu. Lưu trước khi rời?",
            box.Save | box.Discard | box.Cancel,
        )
        if answer == box.Save:
            return self.save()
        return bool(answer == box.Discard)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._may_leave():
            self.player.stop()
            event.accept()
        else:
            event.ignore()

    # --- mốc -------------------------------------------------------------------------------

    def mark_start(self) -> None:
        if self._attempt(lambda: self._marker.start(self.position_ms)):
            self._refresh()

    def mark_end(self) -> None:
        if self._attempt(lambda: self._marker.end(self.position_ms)):
            self._touch()
            self._refresh()

    def delete_mark(self) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self._marker.annotation.marks):
            self._marker.annotation.delete(row)
            self._touch()
            self._refresh()

    def _on_cell_edited(self, row: int, _column: int) -> None:
        cells = [self.table.item(row, column) for column in (0, 1)]
        try:
            start, end = (int(cell.text()) if cell else 0 for cell in cells)
        except ValueError:
            self._say("Mốc phải là số mili giây.")
        else:
            if self._attempt(lambda: self._marker.annotation.edit(row, start, end)):
                self._touch()
        self._refresh()

    def _on_cell_clicked(self, row: int, column: int) -> None:
        mark = self._marker.annotation.marks[row]
        self._show((mark.start_ms, mark.end_ms)[column])

    def save(self) -> bool:
        if not self._clip_id:
            self._say("Chưa chọn clip.")
            return False
        if self._marker.pending_ms is not None:
            self._say("Còn một mốc bắt đầu chưa có kết thúc.")
            return False

        annotator = self.annotator.text().strip()

        def write() -> None:
            existing = read_annotations(self._csv)
            if annotator != self._loaded_as and (self._clip_id, annotator) in existing:
                raise AnnotationError(f"{annotator} đã có bản gán khác cho clip này")
            info = ClipInfo(
                self._clip_id,
                self.person.text().strip(),
                self.session.text().strip(),
                self.split.currentText(),
                annotator,
            )
            save_annotation(self._csv, Annotation(info, self._marker.annotation.marks))

        if not self._attempt(write):
            return False
        self._dirty = False
        self._loaded_as = annotator
        self._say(f"Đã lưu {len(self._marker.annotation.marks)} mốc của {self._clip_id}")
        return True

    def _attempt(self, action: Callable[[], object]) -> bool:
        try:
            action()
        except (AnnotationError, OSError) as error:
            self._say(f"Không thực hiện được: {error}")
            return False
        return True

    def _touch(self) -> None:
        self._dirty = True

    def _refresh(self) -> None:
        marks = self._marker.annotation.marks
        with QSignalBlocker(self.table):
            self.table.setRowCount(len(marks))
            for row, mark in enumerate(marks):
                for column, value in enumerate((mark.start_ms, mark.end_ms)):
                    self.table.setItem(row, column, QTableWidgetItem(str(value)))
        pending = self._marker.pending_ms
        self.pending.setText("" if pending is None else f"Đang mở từ {clock(pending)}")

    def _say(self, text: str) -> None:
        self.status.setText(text)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.videos.is_dir():
        parser.error(f"không thấy thư mục {args.videos}")
    app = QApplication(sys.argv[:1])
    window = AnnotateWindow(args.videos.resolve(), args.csv.resolve())
    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
