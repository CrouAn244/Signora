"""Chạy cửa sổ thật với clip tổng hợp: mỗi khung hình tự mang số thứ tự của nó dưới dạng vạch."""

import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6.QtMultimediaWidgets")
cv2 = pytest.importorskip("cv2")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox, QTableWidgetItem  # noqa: E402

from ml.sequences.annotations import Annotation, ClipInfo, Mark, read_annotations, save_annotation  # noqa: E402
from scripts.annotate_pauses import AnnotateWindow, clock  # noqa: E402
from tests.segmentation.delayed_mp4 import delay_video  # noqa: E402

pytestmark = pytest.mark.gui
FPS, FRAMES, BITS = 25, 75, 7
LATE_MS = 30


@pytest.fixture(scope="module")
def videos(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("quay") / "buổi một"
    folder.mkdir()
    for name in ("clip a.mp4", "clip b.mp4"):
        plain = folder.parent / "tmp.mp4"  # OpenCV không chắc ghi được đường dẫn có dấu
        writer = cv2.VideoWriter(str(plain), cv2.VideoWriter.fourcc(*"mp4v"), FPS, (320, 240))
        assert writer.isOpened()
        for number in range(FRAMES):
            image = np.zeros((240, 320, 3), np.uint8)
            for bit in range(BITS):
                if number >> bit & 1:
                    image[:, bit * 40 : (bit + 1) * 40] = 255
            writer.write(image)
        writer.release()
        plain.replace(folder / name)
    late = delay_video((folder / "clip a.mp4").read_bytes(), LATE_MS)
    (folder / "clip c.mp4").write_bytes(late)
    return folder


@pytest.fixture
def window(
    videos: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[AnnotateWindow]:
    def unexpected(*_: object) -> None:
        raise AssertionError("hộp thoại ngoài dự kiến")  # hộp thoại thật sẽ treo test

    monkeypatch.setattr(QMessageBox, "question", unexpected)
    app = QApplication.instance() or QApplication([])
    view = AnnotateWindow(videos, tmp_path / "mốc.csv")
    view.show()
    yield view
    view.player.stop()
    view.deleteLater()
    app.processEvents()


def _wait(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 8
    while not condition():
        assert time.monotonic() < deadline, "hết giờ chờ"
        QTest.qWait(5)


def _cell(view: AnnotateWindow, row: int, column: int) -> QTableWidgetItem:
    item: QTableWidgetItem | None = view.table.item(row, column)
    assert item is not None
    return item


def _shown(view: AnnotateWindow) -> int:
    """Số thứ tự đọc từ chính khung hình đang hiện."""
    image = view.video.videoSink().videoFrame().toImage()
    return sum(
        1 << bit for bit in range(BITS) if image.pixelColor(bit * 40 + 20, 120).lightness() > 128
    )


def _open(view: AnnotateWindow, row: int = 0) -> None:
    view.clips.setCurrentRow(row)
    _wait(lambda: view.player.duration() > 0 and view.position_ms is not None)


def _seek(view: AnnotateWindow, number: int) -> None:
    view.player.setPosition(round((number + 0.5) * 1000 / FPS))
    _wait(lambda: _shown(view) == number)


def _fill(view: AnnotateWindow, annotator: str = "an") -> None:
    for field, text in ((view.person, "p1"), (view.session, "s1"), (view.annotator, annotator)):
        field.selectAll()
        QTest.keyClicks(field, text)
    QTest.keyClick(view.annotator, Qt.Key.Key_Return)


def test_marks_use_time_of_displayed_frame(window: AnnotateWindow, tmp_path: Path) -> None:
    _open(window)
    _fill(window)
    for first, last in ((10, 25), (40, 60)):
        _seek(window, first)
        QTest.keyClick(window, Qt.Key.Key_S)
        _seek(window, last)
        QTest.keyClick(window, Qt.Key.Key_E)
    expected = [Mark(400, 1000), Mark(1600, 2400)]
    QTest.keyClick(window, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
    path = tmp_path / "mốc.csv"
    assert read_annotations(path)["clip a.mp4", "an"].marks == expected
    before = path.read_bytes()
    assert window.save()
    assert path.read_bytes() == before
    # Bấm vào mốc thì hiện lại đúng khung hình đã đánh dấu.
    window.table.cellClicked.emit(1, 0)
    _wait(lambda: _shown(window) == 40)
    window.table.cellClicked.emit(1, 1)
    _wait(lambda: _shown(window) == 60)


def test_marking_while_playing_and_stepping(window: AnnotateWindow) -> None:
    _open(window)
    QTest.keyClick(window, Qt.Key.Key_Space)
    _wait(lambda: _shown(window) > 8)
    QTest.keyClick(window, Qt.Key.Key_S)
    marked = window._marker.pending_ms
    assert marked is not None
    assert 0 <= _shown(window) * 1000 // FPS - marked <= 1000 // FPS  # phim vẫn đang chạy
    QTest.keyClick(window, Qt.Key.Key_Space)
    _seek(window, 30)
    QTest.keyClick(window, Qt.Key.Key_Right)
    _wait(lambda: _shown(window) == 31)
    QTest.keyClick(window, Qt.Key.Key_Left)
    _wait(lambda: _shown(window) == 30)
    assert window.position_ms == 1200


def test_seek_before_clip_is_loaded_is_not_lost(window: AnnotateWindow, tmp_path: Path) -> None:
    for name in ("clip a.mp4", "clip b.mp4"):
        info = ClipInfo(name, "p1", "s1", "test", "an")
        save_annotation(tmp_path / "mốc.csv", Annotation(info, [Mark(1600, 2400)]))
    window.clips.setCurrentRow(0)
    window.table.cellClicked.emit(0, 0)  # bấm mốc khi clip còn đang nạp
    assert window.player.duration() == 0
    _wait(lambda: _shown(window) == 40)
    assert window.position_ms == 1600
    # Đổi clip ngay thì lệnh tua của clip trước không áp vào clip sau.
    window.clips.setCurrentRow(1)
    window.table.cellClicked.emit(0, 1)
    window.clips.setCurrentRow(0)
    _wait(lambda: window.player.duration() > 0)
    QTest.qWait(700)
    assert _shown(window) == 0


def test_mark_counts_from_the_first_picture(window: AnnotateWindow) -> None:
    """Hình đầu của clip có tiếng thường không ở 0 ms; mốc phải theo gốc của extract_video."""
    window.clips.setCurrentRow(2)
    window.mark_start()
    assert window._marker.pending_ms is None  # clip chưa hiện hình thì không ghi mốc
    _wait(lambda: window.video.videoSink().videoFrame().isValid())
    assert window.video.videoSink().videoFrame().startTime() == LATE_MS * 1000
    assert window.position_ms == 0
    window.seeker.show_at(1000)
    _wait(lambda: _shown(window) == 25)
    window.mark_start()
    assert window._marker.pending_ms == 1000


def test_play_pressed_while_loading_starts_after_first_picture(window: AnnotateWindow) -> None:
    window.clips.setCurrentRow(2)
    window.toggle()
    _wait(lambda: _shown(window) > 5)
    window.toggle()
    number = _shown(window)
    assert window.position_ms == number * 40


def test_typing_in_fields_does_not_mark(window: AnnotateWindow) -> None:
    _open(window)
    window.activateWindow()
    window.session.setFocus()
    QTest.keyClicks(window.session, "se s")
    assert window.session.text() == "se s"
    assert window._marker.pending_ms is None
    assert not window._marker.annotation.marks


def test_edit_and_delete_from_table(window: AnnotateWindow) -> None:
    _open(window)
    _fill(window)
    window._marker.annotation.add(100, 500)
    window._marker.annotation.add(900, 1300)
    window._refresh()
    _cell(window, 0, 1).setText("600")
    assert window._marker.annotation.marks[0] == Mark(100, 600)
    for wrong in ("1000", "50", "abc"):
        _cell(window, 0, 1).setText(wrong)
        assert window._marker.annotation.marks[0] == Mark(100, 600)
        assert _cell(window, 0, 1).text() == "600"
    window.table.selectRow(0)
    QTest.keyClick(window, Qt.Key.Key_Delete)
    assert window._marker.annotation.marks == [Mark(900, 1300)]


def test_save_refuses_open_mark_and_missing_info(window: AnnotateWindow, tmp_path: Path) -> None:
    _open(window)
    assert not window.save()  # chưa có người quay
    _fill(window)
    window.mark_start()
    assert not window.save()
    assert not (tmp_path / "mốc.csv").exists()


def test_switching_clip_asks_before_losing_marks(
    window: AnnotateWindow, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    box = QMessageBox.StandardButton
    answers = [box.Cancel, box.Save]
    monkeypatch.setattr(QMessageBox, "question", lambda *_: answers.pop(0))
    _open(window)
    _fill(window)
    window._marker.annotation.add(100, 500)
    window._touch()
    window.clips.setCurrentRow(1)
    assert window.clips.currentItem().text() == "clip a.mp4"
    assert window._marker.annotation.marks == [Mark(100, 500)]
    window.clips.setCurrentRow(1)
    assert not answers
    assert window._marker.annotation.marks == []
    assert read_annotations(tmp_path / "mốc.csv")["clip a.mp4", "an"].marks == [Mark(100, 500)]
    window.clips.setCurrentRow(0)
    assert window._marker.annotation.marks == [Mark(100, 500)]


def test_other_annotator_is_not_overwritten(window: AnnotateWindow, tmp_path: Path) -> None:
    _open(window)
    _fill(window)
    window._marker.annotation.add(100, 500)
    assert window.save()
    window.clips.setCurrentRow(1)
    _fill(window, "duong")
    window.clips.setCurrentRow(0)
    assert window._marker.annotation.marks == []  # người thứ hai gán độc lập
    window._marker.annotation.add(700, 900)
    window._touch()
    window.annotator.setText("an")
    assert not window.save()
    window.annotator.setText("duong")
    assert window.save()
    saved = read_annotations(tmp_path / "mốc.csv")
    assert saved["clip a.mp4", "an"].marks == [Mark(100, 500)]
    assert saved["clip a.mp4", "duong"].marks == [Mark(700, 900)]


def test_clock() -> None:
    assert clock(61_005) == "01:01.005"
