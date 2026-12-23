"""Chạy hai cửa sổ thật với clip, khung và ảnh tổng hợp."""

import hashlib
import json
import os
import time
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("PySide6.QtMultimediaWidgets")
pytest.importorskip("cv2")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QInputDialog,
    QMessageBox,
    QPushButton,
)

from ml.illustrations.jobs import JobQueue
from ml.illustrations.refs import Workshop
from ml.illustrations.review import ReviewDesk
from ml.illustrations.widgets import Picture
from scripts import illustration_review
from scripts.illustration_frames import FramesWindow
from scripts.illustration_review import ReviewWindow, snapshot_report
from signora.retrieval.snapshot import (
    Snapshot,
    SnapshotSet,
    SnapshotStep,
    pin_snapshot,
    revoke_sets,
    write_snapshot,
)
from tests.illustrations.memory_store import MemoryStore
from tests.illustrations.synthetic import (
    BASIS,
    THREE_HOLDS,
    Library,
    person,
    picture,
    write_basis,
)
from tests.segmentation.delayed_mp4 import delay_video

pytestmark = pytest.mark.gui
WORDS = ("xin_chào", "tạm_biệt")


@pytest.fixture
def app() -> QApplication:
    return QApplication.instance() or QApplication([])


@pytest.fixture
def shop(tmp_path: Path) -> Workshop:
    library = Library(tmp_path / "kho tổng hợp")
    library.add("A0000", WORDS[0])
    holes = [None if i % 9 == 0 else p for i, p in enumerate(THREE_HOLDS)]
    library.add("A0001", WORDS[0], track=holes)
    library.add("B0000", WORDS[1])
    made = library.workshop((*WORDS, "chưa_có"))
    for label_id in (0, 1):
        assert made.build(label_id)[0] == "ok"
    return made


def _wait(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 8
    while not condition():
        assert time.monotonic() < deadline, "hết giờ chờ"
        QTest.qWait(10)


def _click(button: QPushButton) -> None:
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)


# --- duyệt khung ----------------------------------------------------------------------------


@pytest.fixture
def frames(app: QApplication, shop: Workshop) -> Iterator[FramesWindow]:
    window = FramesWindow(shop)
    window.show()
    yield window
    window.close()
    window.deleteLater()
    app.processEvents()


def _select(window: FramesWindow, word: str) -> None:
    [row] = window.labels.findItems(word, Qt.MatchFlag.MatchStartsWith)
    window.labels.setCurrentItem(row)


def test_frames_shows_pairs_and_approves(frames: FramesWindow, shop: Workshop) -> None:
    _select(frames, "xin chào")
    item = frames.item
    assert item is not None
    shown = [c for c in frames.columns if c[0].isVisible()]
    assert len(shown) == len(item.steps)
    assert all(not c[2].pixmap.isNull() and not c[3].pixmap.isNull() for c in shown)
    _wait(lambda: frames.player.position_ms == item.steps[0].t_ms)
    assert frames.player.player.playbackRate() == 0.5
    _click(frames.approve)
    assert "người duyệt" in frames.status.text()
    assert not shop.store.current()[0].is_approved
    frames.reviewer.setText("An")
    _click(frames.approve)
    assert shop.store.current()[0].is_approved
    assert "đã duyệt" in frames.labels.currentItem().text()


def test_frames_moving_a_step_uses_the_displayed_picture(
    frames: FramesWindow, shop: Workshop
) -> None:
    _select(frames, "xin chào")
    assert frames.item is not None
    before = [s.frame_index for s in frames.item.steps]
    _wait(lambda: frames.player.position_ms == before[0] * 40)
    target = before[0] - 3
    frames.player.show_at(target * 40)
    _wait(lambda: frames.player.position_ms == target * 40)
    frames.columns[0][1].click()  # chọn lại mốc đưa hình về mốc đó
    _wait(lambda: frames.player.position_ms == before[0] * 40)
    frames.player.show_at(target * 40)
    _wait(lambda: frames.player.position_ms == target * 40)
    _click(frames.edits[0])
    assert frames.frames == [target, *before[1:]]
    assert not frames.approve.isEnabled()  # chưa xuất lại thì không duyệt được
    _click(frames.edits[3])
    made = shop.store.current()[0]
    assert (made.set_version, made.steps[0].frame_index) == ("v2", target)
    assert frames.approve.isEnabled()


def test_frames_records_the_picture_on_screen_when_video_starts_late(
    app: QApplication, tmp_path: Path
) -> None:
    """Clip thật có tiếng: hình đầu không ở 0 ms theo giờ của Qt."""
    library = Library(tmp_path / "kho")
    clip = library.add("A0000", WORDS[0], cached=False)
    video = library.videos / clip.relative_path
    late = delay_video(video.read_bytes()[: -len("A0000")], 30)
    video.write_bytes(late)
    clip = replace(clip, sha256=hashlib.sha256(late).hexdigest())
    library.catalog["A0000"] = clip
    library.write_cache(clip, person(THREE_HOLDS))
    shop = library.workshop(WORDS)
    assert shop.build(0)[0] == "ok"
    window = FramesWindow(shop)
    window.show()
    _select(window, "xin chào")
    assert window.item is not None
    window.player.show_at(20 * 40)
    _wait(lambda: window.player.position_ms == 20 * 40)
    image = window.player.video.videoSink().videoFrame().toImage()
    bar = image.width() // 7
    row = [image.pixelColor(i * bar + bar // 2, 120).lightness() > 128 for i in range(7)]
    assert sum(1 << i for i, light in enumerate(row) if light) == 20
    assert window._shown_frame() == 20
    window.close()


def test_frames_other_clip_and_missing_word(frames: FramesWindow, shop: Workshop) -> None:
    _select(frames, "xin chào")
    assert frames.clips.currentText() == "A0001"
    frames.change_clip()
    assert frames.item is not None and frames.item.entry_id == "A0001"
    _select(frames, "chưa có")
    assert frames.item is None and not frames.approve.isEnabled()
    assert "chưa có khung" in frames.labels.currentItem().text()


def test_frames_damaged_picture_cannot_be_approved(frames: FramesWindow, shop: Workshop) -> None:
    item = shop.store.current()[1]
    (shop.store.directory(item) / item.steps[1].frame_name).write_bytes(b"hong")
    _select(frames, "tạm biệt")
    assert "sai hash" in frames.columns[1][2].view.text()
    assert not frames.approve.isEnabled()


# --- duyệt ảnh AI ---------------------------------------------------------------------------


@pytest.fixture
def desk(shop: Workshop, tmp_path: Path) -> Iterator[ReviewDesk]:
    for item in shop.store.current().values():
        shop.store.review(item, True, "An")
    with JobQueue(tmp_path / "work", shop.store) as queue:
        write_basis(queue.root, BASIS)
        queue.enqueue("pilot-1", [0, 1])
        for number, (job, _) in enumerate(queue.take(99)):
            result = picture(tmp_path / "result.png", number)
            queue.receive(job.job_id, result, model="fixture")
        yield ReviewDesk(MemoryStore(), queue)


@pytest.fixture
def review(app: QApplication, desk: ReviewDesk, shop: Workshop) -> Iterator[ReviewWindow]:
    window = ReviewWindow(desk, shop.video_root)
    window.show()
    yield window
    window.close()
    window.deleteLater()
    app.processEvents()


def _accept(window: ReviewWindow, text: str) -> None:
    for check in window.checks.values():
        check.setChecked(True)
    window.text.setPlainText(text)
    _click(window.buttons["approved"])


def test_review_whole_flow(
    review: ReviewWindow, desk: ReviewDesk, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert review.list.count() == 2  # ảnh mới tự vào khi mở
    review.list.setCurrentRow(0)
    item = review.item
    assert item is not None and item.ref is not None
    for picture_view in (review.ai, review.stick, review.frame):
        assert not picture_view.pixmap.isNull()
    first = item.ref.steps[0].t_ms
    _wait(lambda: review.player.position_ms == first)
    assert not review.buttons["approved"].isEnabled() and not review.approve.isEnabled()
    review.text.setPlainText("mô tả")
    assert not review.buttons["approved"].isEnabled()
    review.reviewer.setText("An")
    for number in range(1, item.record.step_count + 1):
        assert review.step == number  # tự sang bước kế
        _accept(review, f"bước {number}")
    assert review.approve.isEnabled()
    _click(review.approve)
    assert review.item is not None and review.item.state == "approved"
    _click(review.publish)
    active = desk.store.active()
    assert active is not None and active[1] == 1 and active[0] in review.active.text()
    said = review.status.text()
    assert active[0] in said and "Tạo release mới" in said and "ảnh chưa đổi" in said

    monkeypatch.setattr(QInputDialog, "getText", lambda *_: ("sai động tác", True))
    _click(review.revoke)
    assert desk.store.active() == (active[0], 0)
    assert not review.buttons["wrong"].isEnabled() and not review.approve.isEnabled()
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.No)
    _click(review.pin)
    said = review.status.text()
    assert "Đã thu hồi" in said and "ngừng hiện ngay" in said
    assert "VẪN HIỆN" in said and "deploy.ps1" in said  # release đã ghim ảnh: người dùng phải làm
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
    _click(review.pin)
    assert "Đã chọn lại" in review.status.text() and "rollback.ps1" in review.status.text()


def test_report_names_the_snapshot_and_words_without_images(
    desk: ReviewDesk, shop: Workshop, tmp_path: Path
) -> None:
    root, words = tmp_path / "snapshots", {0: "xin chào", 1: "tạm biệt", 2: "chưa có"}
    desk.sync()
    before = snapshot_report(root, desk, words)
    assert before["snapshot_sha256"] is None and before["snapshot_problem"]
    assert before["words_with_images"] == 0
    assert before["words_without_images"] == {
        "cần duyệt ảnh": ["xin chào", "tạm biệt"],
        "chưa có khung": ["chưa có"],
    }

    item = next(i for i in desk.sets() if i.ref is not None and i.ref.label_id == 0)
    images = {a.image_sha256: desk.image(a) for a in item.latest.values()}
    record = item.record
    chosen = SnapshotSet(
        entry_id=record.entry_id,
        source_sha256=record.source_sha256,
        set_version=record.set_version,
        steps=[
            SnapshotStep(
                step_index=i, image_sha256=a.image_sha256, image_type="png", description_vi="mô tả"
            )
            for i, a in item.latest.items()
        ],
    )
    write_snapshot(root, Snapshot(snapshot_version="ban-1", sets=[chosen]), images)
    pin = pin_snapshot(root, "ban-1")
    # Khung được thay bản mới nhưng bản cũ vẫn đang phục vụ thì từ đó vẫn có ảnh.
    assert item.ref is not None
    shop.rebuild(item.ref, item.ref.entry_id, [12, 20, 36, 50])
    after = snapshot_report(root, desk, words)
    assert after["snapshot_sha256"] == pin.snapshot_sha256 and after["snapshot_problem"] is None
    assert after["words_with_images"] == 1
    assert after["words_without_images"] == {
        "cần duyệt ảnh": ["tạm biệt"],
        "chưa có khung": ["chưa có"],
    }

    revoke_sets(root, [chosen.set_id])
    revoked = snapshot_report(root, desk, words)
    assert revoked["words_with_images"] == 0
    assert revoked["words_without_images"] == {
        "khung chưa được duyệt": ["xin chào"],
        "cần duyệt ảnh": ["tạm biệt"],
        "chưa có khung": ["chưa có"],
    }


def test_report_command(
    desk: ReviewDesk,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("SIGNORA_DATABASE_URL", "postgresql://khong-dung")
    monkeypatch.setattr("psycopg.connect", lambda *_, **__: nullcontext())
    monkeypatch.setattr(illustration_review, "PostgresStore", lambda *_: desk.store)
    folders = {"--refs": desk.queue.refs.root, "--work": desk.queue.root, "--snapshots": tmp_path}
    options = [str(part) for pair in folders.items() for part in pair]
    assert illustration_review.main(["--report", *options]) == 0
    printed = json.loads(capsys.readouterr().out)
    missing = printed["words_without_images"]
    assert printed["snapshot_sha256"] is None and printed["active_snapshot"] is None
    assert sum(map(len, missing.values())) == printed["vocabulary"] == 104
    assert "muốn" in missing["chưa có khung"]


def test_review_regenerated_image_starts_clean(
    review: ReviewWindow, desk: ReviewDesk, tmp_path: Path
) -> None:
    review.list.setCurrentRow(0)
    review.reviewer.setText("An")
    review.text.setPlainText("tay phải đặt ở cằm")
    review.checks["palm"].setChecked(True)
    _click(review.buttons["regenerate"])
    [(job, _)] = desk.queue.take(99)
    desk.queue.receive(job.job_id, picture(tmp_path / "result.png", 77), model="fixture")
    _click(review.refresh)
    assert review.attempts.count() == 2
    assert review.text.toPlainText() == ""
    assert not any(check.isChecked() for check in review.checks.values())
    review.attempts.setCurrentIndex(1)  # xem lại lần cũ để đối chiếu, không quyết định được
    assert review.text.toPlainText() == "tay phải đặt ở cằm"
    assert not any(button.isEnabled() for button in review.buttons.values())


def test_review_broken_image_and_missing_reviewer(review: ReviewWindow, desk: ReviewDesk) -> None:
    review.list.setCurrentRow(1)
    assert review.item is not None
    _accept(review, "mô tả")
    assert "tên người duyệt" in review.status.text()
    assert review.item.latest[1].status == "pending"
    name = review.item.latest[2].staging_name
    (desk.queue.results / name).write_bytes(b"khac")
    review.reviewer.setText("An")
    review.open_step(2)
    assert "sai hash" in review.ai.view.text()
    for check in review.checks.values():
        check.setChecked(True)
    review.text.setPlainText("mô tả")
    assert not review.buttons["approved"].isEnabled()


def test_changing_step_before_clip_is_loaded(review: ReviewWindow) -> None:
    review.list.setCurrentRow(0)
    review.open_step(2)
    assert review.item is not None and review.item.ref is not None
    wanted = review.item.ref.steps[1].t_ms
    _wait(lambda: review.player.position_ms == wanted)


def test_double_click_enlarges_the_picture(review: ReviewWindow) -> None:
    review.list.setCurrentRow(0)
    small = review.ai.view.pixmap().width()
    QTest.mouseDClick(review.ai, Qt.MouseButton.LeftButton)
    [dialog] = review.ai.findChildren(QDialog)
    _wait(lambda: dialog.findChild(Picture).view.pixmap().width() > small)
    dialog.close()


def test_review_filter(review: ReviewWindow) -> None:
    review.filter.setCurrentIndex(review.filter.findData("approved"))
    assert review.list.count() == 0
    review.filter.setCurrentIndex(review.filter.findData("review"))
    assert review.list.count() == 2
