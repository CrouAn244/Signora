"""Duyệt khung tham chiếu trước khi gửi sinh ảnh (SN-031).

python -m scripts.illustration_frames

Mỗi từ một bộ 3-5 mốc: khung gốc và hình que. Đổi mốc hoặc đổi clip tạo bản mới, bản cũ hết hiệu
lực. Chỉ bộ "đã duyệt" mới được đưa vào hàng đợi gửi.
"""

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from ml.illustrations.refs import (
    DEFAULT_CACHE,
    DEFAULT_ROOT,
    RefError,
    RefSet,
    Workshop,
    load_keypoints,
)
from ml.illustrations.steps import MAX_STEPS
from ml.illustrations.widgets import ClipPlayer, Picture

MARKS = {"approved": "đã duyệt", "rejected": "không đạt", "pending": "chờ duyệt"}
REMINDER = (
    "Kiểm trước khi duyệt:\n"
    "• đúng thứ tự, đủ các pha chính của ký hiệu\n"
    "• ảnh nào cũng thấy rõ tay và mặt\n"
    "• hình que khớp tay thật: cam là tay phải, xanh là tay trái\n"
    "• khung không có người khác, biển tên hay chữ riêng tư"
)


def status_of(item: RefSet) -> str:
    return (
        "approved"
        if item.is_approved
        else ("pending" if item.status == "approved" else item.status)
    )


class FramesWindow(QMainWindow):
    def __init__(self, shop: Workshop) -> None:
        super().__init__()
        self._shop = shop
        self._items: dict[int, RefSet] = {}
        self.item: RefSet | None = None
        self.frames: list[int] = []  # mốc đang sửa
        self._times = np.zeros(0, dtype=np.int64)
        self.setWindowTitle("Signora: duyệt khung tham chiếu")
        self.resize(1360, 820)

        self.labels = QListWidget()
        self.labels.currentItemChanged.connect(lambda now, _: self._on_label(now))
        self.columns: list[tuple[QWidget, QRadioButton, Picture, Picture]] = []
        self._group = QButtonGroup(self)
        strip = QHBoxLayout()
        for number in range(MAX_STEPS):
            box, pick = QWidget(), QRadioButton()
            frame, stick = Picture(), Picture()
            frame.title.hide()
            stick.title.hide()
            self._group.addButton(pick, number)
            column = QVBoxLayout(box)
            column.setContentsMargins(2, 0, 2, 0)
            column.addWidget(pick)
            column.addWidget(frame, 1)
            column.addWidget(stick, 1)
            strip.addWidget(box, 1)
            self.columns.append((box, pick, frame, stick))
        self._group.idClicked.connect(self._on_step)
        self.player = ClipPlayer()

        self.info = QLabel()
        self.info.setWordWrap(True)
        self.moments = QLabel()
        self.moments.setWordWrap(True)
        self.clips = QComboBox()
        self.reviewer, self.note = QLineEdit(), QLineEdit()
        self.note.setPlaceholderText("lý do nếu không đạt")
        self.status = QLabel("Chọn một từ ở danh sách bên trái.")
        self.status.setWordWrap(True)
        reminder = QLabel(REMINDER)
        reminder.setWordWrap(True)
        side = QVBoxLayout()
        side.addWidget(self.info)
        side.addWidget(reminder)
        side.addWidget(self.moments)
        self.edits: list[QPushButton] = []
        for text, action in (
            ("Đổi mốc đang chọn sang hình đang hiện", self.move_step),
            ("Thêm mốc tại hình đang hiện", self.add_step),
            ("Bỏ mốc đang chọn", self.drop_step),
            ("Xuất lại với các mốc này", self.export),
        ):
            button = QPushButton(text)
            button.clicked.connect(lambda _=False, run=action: self._guard(run))
            side.addWidget(button)
            self.edits.append(button)
        other = QHBoxLayout()
        other.addWidget(self.clips, 1)
        use = QPushButton("Dùng clip này")
        use.clicked.connect(lambda: self._guard(self.change_clip))
        other.addWidget(use)
        side.addWidget(QLabel("Clip khác của từ này (tốt nhất trước)"))
        side.addLayout(other)
        side.addStretch(1)
        form = QFormLayout()
        form.addRow("Người duyệt", self.reviewer)
        form.addRow("Ghi chú", self.note)
        side.addLayout(form)
        verdict = QHBoxLayout()
        self.approve = QPushButton("Duyệt bộ")
        self.approve.clicked.connect(lambda: self._guard(lambda: self.review(True)))
        reject = QPushButton("Không đạt")
        reject.clicked.connect(lambda: self._guard(lambda: self.review(False)))
        verdict.addWidget(self.approve)
        verdict.addWidget(reject)
        side.addLayout(verdict)
        side.addWidget(self.status)

        middle = QVBoxLayout()
        middle.addLayout(strip, 3)
        middle.addWidget(self.player, 2)
        layout = QHBoxLayout()
        self.labels.setMaximumWidth(230)
        layout.addWidget(self.labels)
        layout.addLayout(middle, 1)
        panel = QWidget()
        panel.setLayout(side)
        panel.setFixedWidth(320)
        layout.addWidget(panel)
        root = QWidget()
        root.setLayout(layout)
        self.setCentralWidget(root)
        self.reload()

    # --- danh sách --------------------------------------------------------------------------

    def reload(self, select: int | None = None) -> None:
        self._items = self._shop.store.current()
        with QSignalBlocker(self.labels):
            self.labels.clear()
            for label_id, label in sorted(self._shop.labels.items(), key=lambda p: p[1].label_vi):
                item = self._items.get(label_id)
                mark = MARKS[status_of(item)] if item else "chưa có khung"
                row = QListWidgetItem(f"{label.label_vi}  ({mark})")
                row.setData(Qt.ItemDataRole.UserRole, label_id)
                self.labels.addItem(row)
                if label_id == select:
                    self.labels.setCurrentItem(row)
        if select is not None:
            self._open(self._items.get(select))

    def _on_label(self, row: QListWidgetItem | None) -> None:
        if row is not None:
            self._guard(lambda: self._open(self._items.get(row.data(Qt.ItemDataRole.UserRole))))

    def _open(self, item: RefSet | None) -> None:
        self.item = item
        self.approve.setEnabled(item is not None)
        for box, *_ in self.columns:
            box.setVisible(item is not None)
        self.clips.clear()
        if item is None:
            self.frames = []
            self.player.close_clip()
            self.info.setText(
                "Từ này chưa có khung. Chạy: python -m scripts.illustration_refs build"
            )
            self.moments.clear()
            return
        clip = self._shop.gate.check(item.entry_id)
        self._times = load_keypoints(self._shop.cache, clip).t_ms
        self.frames = [step.frame_index for step in item.steps]
        warnings = "".join(f"\n⚠ {text}" for text in item.warnings)
        self.info.setText(
            f"<b>{item.label_vi}</b> · {item.entry_id} · bản {item.set_version}"
            f"<br>{MARKS[status_of(item)]}{warnings.replace(chr(10), '<br>')}"
        )
        self.clips.addItems(item.alternatives)
        for number, (box, pick, frame, stick) in enumerate(self.columns):
            box.setVisible(number < len(item.steps))
            if number < len(item.steps):
                step = item.steps[number]
                pick.setText(f"Mốc {number + 1}: {step.t_ms} ms")
                try:
                    images = self._shop.store.images(item, step)
                except RefError as error:
                    frame.show_text(str(error))
                    stick.show_text("")
                    self.approve.setEnabled(False)
                else:
                    frame.show_bytes(images[0])
                    stick.show_bytes(images[1])
        self.columns[0][1].setChecked(True)
        self.player.open(self._shop.video_root / item.video_file, item.steps[0].t_ms)
        self._show_moments()
        self._say("")

    def _on_step(self, number: int) -> None:
        if self.item is not None and number < len(self.item.steps):
            self.player.show_at(self.item.steps[number].t_ms)

    # --- sửa mốc ----------------------------------------------------------------------------

    def _shown_frame(self) -> int:
        shown = self.player.position_ms
        if shown is None:
            raise ValueError("clip chưa hiện hình, chờ một chút")
        return int(np.abs(self._times - shown).argmin())

    def move_step(self) -> None:
        number = self._group.checkedId()
        if number < len(self.frames):
            self._edit([*self.frames[:number], self._shown_frame(), *self.frames[number + 1 :]])

    def add_step(self) -> None:
        self._edit([*self.frames, self._shown_frame()])

    def drop_step(self) -> None:
        number = self._group.checkedId()
        self._edit([f for i, f in enumerate(self.frames) if i != number])

    def _edit(self, frames: list[int]) -> None:
        self.frames = sorted(set(frames))
        self._show_moments()

    def _show_moments(self) -> None:
        text = ", ".join(str(int(self._times[i])) for i in self.frames)
        changed = self.item and self.frames != [s.frame_index for s in self.item.steps]
        self.moments.setText(f"Mốc (ms): {text}" + (" — chưa xuất lại" if changed else ""))
        self.approve.setEnabled(self.approve.isEnabled() and not changed)

    def export(self) -> None:
        if self.item is not None:
            self._rebuild(self.item.entry_id, self.frames)

    def change_clip(self) -> None:
        if self.item is not None and self.clips.currentText():
            self._rebuild(self.clips.currentText(), None)

    def _rebuild(self, video_id: str, frames: list[int] | None) -> None:
        assert self.item is not None
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            made = self._shop.rebuild(self.item, video_id, frames)
        finally:
            QApplication.restoreOverrideCursor()
        self.reload(made.label_id)
        self._say(f"Đã xuất bản {made.set_version}, chờ duyệt.")

    # --- duyệt ------------------------------------------------------------------------------

    def review(self, approve: bool) -> None:
        if self.item is None:
            return
        done = self._shop.store.review(self.item, approve, self.reviewer.text(), self.note.text())
        self.note.clear()
        self.reload(done.label_id)
        self._say("Đã duyệt bộ khung." if approve else "Đã đánh dấu không đạt.")

    def _guard(self, action: Callable[[], object]) -> None:
        try:
            action()
        except (ValueError, OSError) as error:
            self._say(f"Không thực hiện được: {error}")

    def _say(self, text: str) -> None:
        self.status.setText(text)

    def closeEvent(self, event: QCloseEvent) -> None:
        self.player.close_clip()
        event.accept()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--video-root", type=Path)
    args = parser.parse_args(argv)
    app = QApplication(sys.argv[:1])
    window = FramesWindow(Workshop.open(args.root, args.cache, args.video_root))
    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
