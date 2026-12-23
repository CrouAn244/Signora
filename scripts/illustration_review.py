"""Duyệt ảnh minh hoạ do AI sinh, phát hành và thu hồi bộ (SN-033).

  python -m scripts.illustration_review            mở cửa sổ duyệt
  python -m scripts.illustration_review --report   in số liệu bàn giao rồi thoát

Cần SIGNORA_DATABASE_URL (đã chạy migration 0003). Ảnh, khung và hồ sơ chỉ ở máy này.
API đọc thẳng thư mục phát hành thì đổi theo ngay; API chạy bằng release có ghim ảnh thì chỉ đổi khi
chạy deploy.ps1.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import psycopg
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ml.data.manifests import load_manifest
from ml.illustrations.jobs import DEFAULT_WORK, JobQueue
from ml.illustrations.refs import DEFAULT_ROOT, RefError, RefStore, find_video_root
from ml.illustrations.review import (
    CHECKLIST,
    DEFAULT_SNAPSHOTS,
    Attempt,
    Decision,
    DeskSet,
    PostgresStore,
    ReviewDesk,
)
from ml.illustrations.widgets import ClipPlayer, Picture
from signora.retrieval.snapshot import SnapshotError, read_active

STATES = {
    "review": "cần duyệt ảnh",
    "ready": "chờ duyệt bộ",
    "waiting": "chờ sinh ảnh",
    "approved": "đã duyệt",
    "revoked": "đã thu hồi",
}
STATUSES = {
    "pending": "chờ duyệt",
    "approved": "đạt",
    "wrong": "sai",
    "regenerate": "sinh lại",
}
# Công cụ này không biết API đang chạy theo cách nào nên câu báo phải nói cả hai.
PINNED = "Nếu API chạy bằng release có ghim ảnh (manifest có mục illustrations)"
REVOKED = (
    "Đã thu hồi vĩnh viễn bộ này.\n"
    "Nếu API đọc thẳng thư mục phát hành: ảnh ngừng hiện ngay.\n"
    f"{PINNED}: ảnh VẪN HIỆN cho tới khi bạn chạy lại scripts\\deploy.ps1 với manifest đang chạy, "
    "ở D:\\signora-releases\\releases\\<phiên bản trong current.txt>\\manifest.json."
)
SELECTED = (
    "{done} {version}.\n"
    "Nếu API đọc thẳng thư mục phát hành: dùng bản này ngay.\n"
    f"{PINNED}: ảnh chưa đổi. {{todo}}"
)


def snapshot_report(root: Path, desk: ReviewDesk, words: Mapping[int, str]) -> dict[str, object]:
    """Hash của bản đang chọn (đúng số release manifest ghim) và từ chưa có ảnh trong bản đó."""
    digest = problem = None
    live: set[str] = set()
    try:
        current, images, revoked = read_active(root)
        digest = hashlib.sha256((images.parent / "snapshot.json").read_bytes()).hexdigest()
        live = {item.set_id for item in current.sets} - revoked
    except SnapshotError as error:
        problem = str(error)
    # Bộ khung có thể đã được thay bằng bản mới trong khi bản cũ vẫn đang phục vụ.
    served = {
        ref.label_id for ref in desk.queue.refs.all() if f"{ref.entry_id}/{ref.set_version}" in live
    }
    refs = desk.queue.refs.current()
    states = {(i.record.entry_id, i.record.set_version): i.state for i in desk.sets()}
    missing: dict[str, list[str]] = {}
    for label_id, word in words.items():
        if label_id in served:
            continue
        ref = refs.get(label_id)
        state = states.get((ref.entry_id, ref.set_version)) if ref else None
        if ref is None:
            reason = "chưa có khung"
        elif state is None:
            reason = "chưa sinh ảnh" if ref.is_approved else "khung chưa được duyệt"
        elif state == "approved":
            reason = "đã duyệt, chưa phát hành"
        else:
            reason = STATES[state]
        missing.setdefault(reason, []).append(word)
    return {
        "snapshot_sha256": digest,
        "snapshot_problem": problem,
        "words_with_images": len(served & words.keys()),
        "words_without_images": missing,
    }


class ReviewWindow(QMainWindow):
    def __init__(self, desk: ReviewDesk, video_root: Path) -> None:
        super().__init__()
        self._desk, self._video_root = desk, video_root
        self._sets: dict[int, DeskSet] = {}
        self.item: DeskSet | None = None
        self.step = 1
        self._opened_at = time.monotonic()
        self.setWindowTitle("Signora: duyệt ảnh minh hoạ")
        self.resize(1440, 860)

        self.filter = QComboBox()
        self.filter.addItem("Tất cả", None)
        for key, text in STATES.items():
            self.filter.addItem(text.capitalize(), key)
        self.filter.currentIndexChanged.connect(lambda _: self._fill_list())
        self.list = QListWidget()
        self.list.currentItemChanged.connect(lambda now, _: self._on_set(now))
        self.refresh = QPushButton("Nhận ảnh mới")
        self.refresh.clicked.connect(lambda: self._guard(self.sync))
        left = QVBoxLayout()
        left.addWidget(self.filter)
        left.addWidget(self.list, 1)
        left.addWidget(self.refresh)

        self._steps_row = QHBoxLayout()
        self._steps = QButtonGroup(self)
        self._steps.idClicked.connect(lambda number: self._guard(lambda: self.open_step(number)))
        self.attempts = QComboBox()
        self.attempts.currentIndexChanged.connect(lambda _: self._guard(self._show_attempt))
        head = QHBoxLayout()
        head.addLayout(self._steps_row)
        head.addStretch(1)
        head.addWidget(QLabel("Lần sinh"))
        head.addWidget(self.attempts)
        self.ai = Picture("Ảnh AI")
        self.stick = Picture("Hình que (cam: tay phải, xanh: tay trái)")
        self.frame = Picture("Khung gốc")
        pictures = QHBoxLayout()
        for picture in (self.ai, self.stick, self.frame):
            pictures.addWidget(picture, 1)
        self.player = ClipPlayer()
        middle = QVBoxLayout()
        middle.addLayout(head)
        middle.addLayout(pictures, 3)
        middle.addWidget(self.player, 2)

        self.info = QLabel()
        self.info.setWordWrap(True)
        self.reviewer = QLineEdit()
        self.reviewer.setPlaceholderText("Người duyệt")
        self.text = QPlainTextEdit()
        self.text.setPlaceholderText("Mô tả động tác của bước này, ví dụ: tay phải khép, đặt ở cằm")
        self.text.setMaximumHeight(90)
        self.checks = {name: QCheckBox(label) for name, label in CHECKLIST.items()}
        self.buttons: dict[Decision, QPushButton] = {}
        decisions = QHBoxLayout()
        choices: tuple[tuple[Decision, str], ...] = (
            ("approved", "Đạt"),
            ("wrong", "Sai"),
            ("regenerate", "Sinh lại"),
        )
        for decision, label in choices:
            button = QPushButton(label)
            button.clicked.connect(
                lambda _=False, chosen=decision: self._guard(lambda: self.decide(chosen))
            )
            decisions.addWidget(button)
            self.buttons[decision] = button
        image_box = QGroupBox("Ảnh đang xem")
        column = QVBoxLayout(image_box)
        for check in self.checks.values():
            check.toggled.connect(lambda _: self._enable())
            column.addWidget(check)
        self.text.textChanged.connect(self._enable)
        column.addWidget(self.text)
        column.addLayout(decisions)

        set_box = QGroupBox("Cả bộ")
        self.approve = QPushButton("Duyệt trọn bộ")
        self.approve.clicked.connect(lambda: self._guard(self.approve_set))
        self.revoke = QPushButton("Thu hồi…")
        self.revoke.clicked.connect(lambda: self._guard(self.revoke_set))
        row = QHBoxLayout(set_box)
        row.addWidget(self.approve)
        row.addWidget(self.revoke)

        release_box = QGroupBox("Bản đang chọn để phục vụ")
        self.active = QLabel()
        self.active.setWordWrap(True)
        self.publish = QPushButton("Phát hành các bộ đã duyệt")
        self.publish.clicked.connect(lambda: self._guard(self.publish_sets))
        self.versions = QComboBox()
        self.pin = QPushButton("Quay về bản này")
        self.pin.clicked.connect(lambda: self._guard(self.pin_version))
        release = QVBoxLayout(release_box)
        release.addWidget(self.active)
        release.addWidget(self.publish)
        back = QHBoxLayout()
        back.addWidget(self.versions, 1)
        back.addWidget(self.pin)
        release.addLayout(back)

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        right = QVBoxLayout()
        for widget in (self.info, self.reviewer, image_box, set_box, release_box, self.status):
            right.addWidget(widget)
        right.addStretch(1)

        layout = QHBoxLayout()
        for side, width in ((left, 250), (None, 0), (right, 340)):
            if side is None:
                layout.addLayout(middle, 1)
                continue
            panel = QWidget()
            panel.setLayout(side)
            panel.setFixedWidth(width)
            layout.addWidget(panel)
        root = QWidget()
        root.setLayout(layout)
        self.setCentralWidget(root)
        self._open(None)
        self._guard(self.sync)

    # --- danh sách --------------------------------------------------------------------------

    def sync(self) -> None:
        added = self._desk.sync()
        self._reload()
        self._say(f"Nhận thêm {added} ảnh mới." if added else "Không có ảnh mới.")

    def _reload(self) -> None:
        keep = self.item.record.set_id if self.item else None
        self._sets = {item.record.set_id: item for item in self._desk.sets()}
        self._fill_list(keep)
        self._open(self._sets.get(keep) if keep is not None else None)
        active = self._desk.store.active()
        self.active.setText(f"{active[0]}: {active[1]} bộ" if active else "Chưa phát hành bản nào")
        self.versions.clear()
        self.versions.addItems(self._desk.store.snapshots())
        self.pin.setEnabled(self.versions.count() > 0)

    def _fill_list(self, keep: int | None = None) -> None:
        wanted = self.filter.currentData()
        with QSignalBlocker(self.list):
            self.list.clear()
            for set_id, item in self._sets.items():
                if wanted not in (None, item.state):
                    continue
                row = QListWidgetItem(f"{self._name(item)}  ({STATES[item.state]})")
                row.setData(Qt.ItemDataRole.UserRole, set_id)
                self.list.addItem(row)
                if set_id == keep:
                    self.list.setCurrentItem(row)

    @staticmethod
    def _name(item: DeskSet) -> str:
        return (
            item.ref.label_vi if item.ref else f"{item.record.entry_id} {item.record.set_version}"
        )

    def _on_set(self, row: QListWidgetItem | None) -> None:
        if row is not None:
            self.step = 1
            self._guard(lambda: self._open(self._sets[row.data(Qt.ItemDataRole.UserRole)]))

    def _open(self, item: DeskSet | None) -> None:
        self.item = item
        while (taken := self._steps_row.takeAt(0)) is not None:
            taken.widget().deleteLater()
        for button in self._steps.buttons():
            self._steps.removeButton(button)
        if item is None:
            self.info.setText("Chọn một bộ ở danh sách bên trái.")
            self.attempts.clear()
            for picture in (self.ai, self.stick, self.frame):
                picture.show_text("")
            self.player.close_clip()
            self._enable()
            return
        for number in range(1, item.record.step_count + 1):
            latest = item.latest.get(number)
            state = STATUSES[latest.status] if latest else "chưa có ảnh"
            button = QPushButton(f"Bước {number}: {state}")
            button.setCheckable(True)
            self._steps.addButton(button, number)
            self._steps_row.addWidget(button)
        self.info.setText(
            f"<b>{self._name(item)}</b> · {item.record.entry_id} · {item.record.set_version}"
            f"<br>{STATES[item.state].capitalize()}"
            + ("" if item.ref else "<br>⚠ Khung tham chiếu đã được thay, bộ này không duyệt được")
        )
        self.open_step(min(self.step, item.record.step_count))

    def open_step(self, number: int) -> None:
        assert self.item is not None
        self.step = number
        self._steps.button(number).setChecked(True)
        with QSignalBlocker(self.attempts):
            self.attempts.clear()
            for attempt in reversed(self.item.history(number)):
                self.attempts.addItem(f"{attempt.attempt} ({STATUSES[attempt.status]})", attempt)
        ref = self.item.ref
        if ref is None:
            self.stick.show_text("Không còn khung tham chiếu")
            self.frame.show_text("")
            self.player.close_clip()
        else:
            step = ref.steps[number - 1]
            try:
                frame, stick = self._desk.queue.refs.images(ref, step)
            except RefError as error:
                self.frame.show_text(str(error))
                self.stick.show_text("")
            else:
                self.frame.show_bytes(frame)
                self.stick.show_bytes(stick)
            self.frame.title.setText(f"Khung gốc, {step.t_ms} ms")
            self.player.open(self._video_root / ref.video_file, step.t_ms)
        self._show_attempt()

    def _show_attempt(self) -> None:
        attempt = self.attempt
        self._opened_at = time.monotonic()
        with QSignalBlocker(self.text):
            self.text.setPlainText(attempt.description_vi if attempt else "")
        for check in self.checks.values():
            with QSignalBlocker(check):
                check.setChecked(False)  # lần sinh mới không kế thừa kết quả kiểm
        if attempt is None:
            self.ai.show_text("Chưa có ảnh cho bước này")
        else:
            try:
                self.ai.show_bytes(self._desk.image(attempt))
            except ValueError as error:
                self.ai.show_text(str(error))
        self._enable()

    @property
    def attempt(self) -> Attempt | None:
        found: Attempt | None = self.attempts.currentData()
        return found

    def _enable(self) -> None:
        attempt, item = self.attempt, self.item
        newest = item is not None and attempt is not None and attempt == item.latest.get(self.step)
        usable = newest and item is not None and not item.record.revoked
        for name in ("wrong", "regenerate"):
            self.buttons[name].setEnabled(usable)
        complete = all(check.isChecked() for check in self.checks.values())
        shown = not self.ai.pixmap.isNull()
        described = bool(self.text.toPlainText().strip())
        self.buttons["approved"].setEnabled(usable and complete and described and shown)
        self.approve.setEnabled(item is not None and item.state == "ready")
        self.revoke.setEnabled(item is not None and not item.record.revoked)

    # --- thao tác ---------------------------------------------------------------------------

    def decide(self, decision: Decision) -> None:
        if self.item is None or self.attempt is None:
            return
        self._desk.decide(
            self.item,
            self.attempt,
            decision,
            self.reviewer.text(),
            self.text.toPlainText(),
            [name for name, check in self.checks.items() if check.isChecked()],
            time.monotonic() - self._opened_at,
        )
        if decision == "approved" and self.step < self.item.record.step_count:
            self.step += 1
        self._reload()
        self._say(f"Đã ghi: {STATUSES[decision]}.")

    def approve_set(self) -> None:
        if self.item is not None:
            digest = self._desk.approve_set(self.item, self.reviewer.text())
            self._reload()
            self._say(f"Đã duyệt trọn bộ, mã nội dung {digest[:12]}.")

    def revoke_set(self) -> None:
        if self.item is None:
            return
        reason, agreed = QInputDialog.getText(
            self, "Thu hồi bộ", "Thu hồi là vĩnh viễn với phiên bản này. Lý do:"
        )
        if agreed:
            self._desk.revoke_set(self.item, self.reviewer.text(), reason)
            self._reload()
            self._say(REVOKED)

    def publish_sets(self) -> None:
        version = self._desk.publish(self.reviewer.text())
        self._reload()
        todo = "Tạo release mới ghim bản này rồi chạy scripts\\deploy.ps1."
        self._say(SELECTED.format(done="Đã phát hành và chọn", version=version, todo=todo))

    def pin_version(self) -> None:
        version = self.versions.currentText()
        yes = QMessageBox.StandardButton.Yes
        text = f"Chọn lại bản {version}? Bộ đã thu hồi vẫn bị chặn."
        if version and QMessageBox.question(self, "Quay về bản cũ", text) == yes:
            self._desk.store.pin(version)
            self._reload()
            todo = "Chạy scripts\\rollback.ps1 về release có bản này, hoặc tạo release mới."
            self._say(SELECTED.format(done="Đã chọn lại", version=version, todo=todo))

    def _guard(self, action: Callable[[], object]) -> None:
        try:
            action()
        except (ValueError, OSError) as error:
            self._say(f"Không thực hiện được: {error}")
        except psycopg.Error as error:
            self._say(f"Lỗi cơ sở dữ liệu ({type(error).__name__}). Kiểm PostgreSQL rồi thử lại.")

    def _say(self, text: str) -> None:
        self.status.setText(text)

    def closeEvent(self, event: QCloseEvent) -> None:
        self.player.close_clip()
        event.accept()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--refs", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--snapshots", type=Path, default=DEFAULT_SNAPSHOTS)
    parser.add_argument("--video-root", type=Path)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args(argv)
    url = os.environ.get("SIGNORA_DATABASE_URL", "")
    if not url:
        print("Thiếu SIGNORA_DATABASE_URL", file=sys.stderr)
        return 2
    try:
        conn = psycopg.connect(url, autocommit=True, connect_timeout=5)
    except psycopg.Error as error:
        print(f"Không kết nối được PostgreSQL ({type(error).__name__})", file=sys.stderr)
        return 1
    with conn, JobQueue(args.work, RefStore(args.refs)) as queue:
        desk = ReviewDesk(PostgresStore(conn, args.snapshots), queue)
        if args.report:
            words = {label.label_id: label.label_vi for label in load_manifest("app-demo").labels}
            report = desk.report(list(words)) | snapshot_report(args.snapshots, desk, words)
            print(json.dumps(report, ensure_ascii=False, indent=1))
            return 0
        app = QApplication(sys.argv[:1])
        window = ReviewWindow(desk, args.video_root or find_video_root())
        window.show()
        return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
