"""App thật (offscreen) với API giả, camera và bộ trích keypoint tổng hợp."""

import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("cv2")
pytest.importorskip("pytestqt")

from PySide6.QtGui import QImage

from apps.desktop import theme
from apps.desktop.camera import CameraController, CameraError, CameraState, LatestFrame, RawFrame
from apps.desktop.capture import TrackedFrame
from apps.desktop.capture_panel import Turn
from apps.desktop.config import Settings
from apps.desktop.context import ApiState, NetTask
from apps.desktop.entry_view import AI_NOTE
from apps.desktop.lookup_tab import PartCard
from apps.desktop.main_window import MainWindow
from apps.desktop.player import ClipPlayer
from apps.desktop.widgets import PreviewWidget
from signora.contracts.lookup import (
    Entry,
    IllustrationSet,
    IllustrationStep,
    LookupRequest,
    LookupResponse,
    Match,
    UnsupportedPart,
)
from signora.contracts.results import ApiError, ErrorCode, SegmentStatus
from signora.contracts.sequence import MAX_REST_FRAMES
from signora.contracts.stream import Cancel, Reset
from tests.desktop.fake_api import FakeApi, segment, version_info
from tests.desktop.synthetic import (
    HEIGHT,
    WIDTH,
    SyntheticBackend,
    SyntheticCamera,
    clip,
    figure,
    step_image,
)

pytestmark = pytest.mark.gui
ACCEPTED, UNCERTAIN = SegmentStatus.ACCEPTED, SegmentStatus.UNCERTAIN


class App:
    def __init__(self, qtbot: Any, api: FakeApi) -> None:
        self.qtbot, self.api = qtbot, api
        self.backend = SyntheticBackend()
        self.open_camera: Callable[[], Any] = lambda: SyntheticCamera(fps=120)
        settings = Settings(
            api_url=api.url,
            countdown_s=0,
            request_timeout_s=1,
            stream_close_timeout_s=1,
            camera_stall_s=1,
        )
        self.window = MainWindow(settings, self.backend, lambda: self.open_camera())
        self.window.show()

    def until(self, condition: Callable[[], object], timeout: int = 8000) -> None:
        self.qtbot.waitUntil(lambda: bool(condition()), timeout=timeout)

    def ready(self, tab: int = 0, *, camera: bool = True) -> None:
        self.until(lambda: self.window.context.ready)
        self.window.tabs.setCurrentIndex(tab)
        if camera:
            self.window.camera.start()
            self.until(lambda: self.window.camera.state is CameraState.ON)


@pytest.fixture
def app(qtbot: Any, api: FakeApi) -> Iterator[App]:
    value = App(qtbot, api)
    yield value
    value.window.close()
    assert value.window.clean, "còn luồng chưa dừng sau khi đóng app"


# Camera


def test_latest_frame_replaces_old_and_counts() -> None:
    slot = LatestFrame()
    for seq in range(3):
        slot.put(RawFrame(seq, seq * 10, None))
    taken = slot.take()
    assert taken is not None and taken.seq == 2
    assert slot.dropped == 2
    slot.close()
    assert slot.take() is None


def test_slow_extractor_drops_frames_but_keeps_real_time(qtbot: Any) -> None:
    backend = SyntheticBackend(delay_s=0.05)
    camera = CameraController(backend, lambda: SyntheticCamera(fps=100), 5)
    frames: list[TrackedFrame] = []
    camera.tracked.connect(frames.append)
    started = time.perf_counter()
    camera.start()
    qtbot.waitUntil(lambda: len(frames) >= 8, timeout=5000)
    elapsed = (time.perf_counter() - started) * 1000
    assert camera.shutdown()
    seqs = [f.seq for f in frames]
    times = [f.t_ms for f in frames]
    assert seqs == sorted(set(seqs)) and seqs[-1] > 2 * len(seqs)
    assert times == sorted(set(times))
    # Khoảng cách thời gian phản ánh thời gian thật (~50 ms), không phải 10 ms của nhịp camera.
    assert (times[-1] - times[0]) / (len(times) - 1) > 40
    assert times[-1] <= elapsed
    assert backend.closed == [True]


def test_camera_open_error_then_retry(app: App) -> None:
    def refuse() -> Any:
        raise CameraError("Không mở được camera")

    good, app.open_camera = app.open_camera, refuse
    app.window.camera.start()
    app.until(lambda: app.window.camera.state is CameraState.ERROR)
    panel = app.window.word.panel
    assert "Không mở được camera" in panel.preview.message or "chặn" in panel.preview.message
    assert panel.open_settings.isVisible()
    app.open_camera = good
    panel.toggle_camera.click()
    app.until(lambda: app.window.camera.state is CameraState.ON)
    assert not panel.open_settings.isVisible()


def test_blocked_camera_shows_windows_guide(app: App, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("apps.desktop.camera.camera_blocked_by_windows", lambda: True)
    camera = SyntheticCamera(fps=500)
    camera.unplugged.set()
    app.open_camera = lambda: camera
    app.window.camera.start()
    app.until(lambda: app.window.camera.state is CameraState.ERROR)
    assert "Windows đang chặn camera" in app.window.word.panel.preview.message


def test_camera_that_hangs_is_reported(app: App) -> None:
    release = threading.Event()

    class Hanging(SyntheticCamera):
        def read(self) -> Any:
            release.wait(10)
            return super().read()

    app.open_camera = Hanging
    app.window.camera.start()
    app.until(lambda: app.window.camera.state is CameraState.ERROR)
    assert "không gửi hình" in app.window.camera.problem
    release.set()


def test_broken_extractor_is_reported(app: App) -> None:
    app.backend.error = ValueError("sai hash model")
    app.window.camera.start()
    app.until(lambda: app.window.camera.state is CameraState.ERROR)
    assert "sai hash model" in app.window.camera.problem


def test_stop_then_start_quickly(app: App) -> None:
    app.ready()
    app.window.camera.stop()
    app.window.camera.start()
    app.until(lambda: app.window.camera.state is CameraState.ON)


@pytest.mark.parametrize("mirrored", [False, True])
def test_overlay_lands_on_the_right_hand_side(qtbot: Any, mirrored: bool) -> None:
    """Tay trái (cam) ở nửa phải ảnh gốc, sang nửa trái khi lật gương; khung có viền letterbox."""
    import numpy as np

    preview = PreviewWidget()
    qtbot.addWidget(preview)
    preview.resize(1000, 480)
    preview.set_mirrored(mirrored)
    marks = figure(0)
    pixels = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    pixels[:, : WIDTH // 4] = (0, 0, 255)  # dải đỏ ở mép trái ảnh gốc
    preview.show_frame(pixels, TrackedFrame(0, 0, marks.points, marks.mask, WIDTH, HEIGHT))
    image = preview.grab().toImage().convertToFormat(QImage.Format.Format_RGB888)
    data = np.frombuffer(image.constBits(), np.uint8).reshape(480, image.bytesPerLine())
    view = data[:, : 1000 * 3].reshape(480, 1000, 3).astype(int)

    def centre(colour: str) -> float:
        want = [int(colour[i : i + 2], 16) for i in (1, 3, 5)]
        columns = np.nonzero((abs(view - want).sum(axis=2) < 12).any(axis=0))[0]
        assert len(columns)
        return float(columns.mean())

    wrist_x = float(marks.points[25, 0])
    expected = 180 + (1 - wrist_x if mirrored else wrist_x) * 640
    assert abs(centre(theme.LEFT_HAND) - expected) < 25
    assert (centre(theme.LEFT_HAND) < centre(theme.RIGHT_HAND)) is mirrored
    red = np.nonzero((view[5] == [255, 0, 0]).all(axis=1))[0]
    assert (red.min(), red.max()) == ((660, 819) if mirrored else (180, 339))


# Tab Một từ


def record(app: App, frames: int = 5) -> None:
    word = app.window.word
    word.panel.primary.click()
    app.until(lambda: word._recorder and len(word._recorder.frames) >= frames)
    word.panel.primary.click()


def test_word_turn_from_camera_to_confirm(app: App) -> None:
    app.ready()
    record(app)
    word = app.window.word
    app.until(lambda: word.card)
    sent = app.api.script.sequences[0]
    assert sent.frames[0].seq == 0 and sent.frames[0].t_ms == 0
    assert (sent.width, sent.height, sent.fps_nominal) == (WIDTH, HEIGHT, 120)
    assert word.card and word.card.word == "cảm ơn"
    word.confirm()
    assert word.confirmed == ["cảm ơn"] and word.card is None
    assert word.words.text() == "cảm ơn"


def test_uncertain_word_cannot_be_confirmed_until_chosen(app: App) -> None:
    app.api.script.recognize = lambda _: segment(["ăn", "uống*"], status=UNCERTAIN)
    app.ready()
    record(app)
    word = app.window.word
    app.until(lambda: word.card)
    word.confirm()
    assert word.confirmed == []
    assert word.card
    word._choose(word.card.candidates[1].label_id)
    word.confirm()
    assert word.confirmed == ["uống"]


def test_cancel_drops_late_result(app: App) -> None:
    app.api.script.delay_s = 0.4
    app.ready()
    record(app)
    word = app.window.word
    app.until(lambda: app.api.script.sequences)
    word.panel.cancel.click()
    assert word.panel.turn is Turn.IDLE
    app.qtbot.wait(700)
    assert word.card is None and word.stack.currentWidget() is word.empty


def test_result_already_queued_is_dropped_by_cancel(app: App) -> None:
    async def answer() -> int:
        return 1

    task = NetTask(app.window.context.network, answer(), app.window)
    got: list[object] = []
    task.done.connect(got.append)
    task._future.result(5)  # đã xong nhưng tín hiệu còn nằm trong hàng đợi của luồng UI
    task.cancel()
    app.qtbot.wait(50)
    assert got == []


def test_timeout_then_resend_same_turn(app: App) -> None:
    app.ready()
    app.api.script.delay_s = 1.5
    record(app)
    word = app.window.word
    app.until(lambda: word.stack.currentWidget() is word.error)
    assert "không phản hồi kịp" in word.error_text.text()
    app.api.script.delay_s = 0
    word.retry.click()
    app.until(lambda: word.card)
    first, second = app.api.script.sequences
    assert first == second


def test_api_error_message_is_vietnamese(app: App) -> None:
    app.api.script.error = (413, ApiError(code=ErrorCode.PAYLOAD_TOO_LARGE, message="x"))
    app.ready()
    record(app)
    word = app.window.word
    app.until(lambda: word.stack.currentWidget() is word.error)
    assert "quá dài" in word.error_text.text()


def test_camera_lost_during_turn_cancels_turn(app: App) -> None:
    camera = SyntheticCamera(fps=120)
    app.open_camera = lambda: camera
    app.ready()
    word = app.window.word
    word.panel.primary.click()
    camera.unplugged.set()
    app.until(lambda: app.window.camera.state is CameraState.ERROR)
    assert word.panel.turn is Turn.IDLE
    assert "bị huỷ" in word.error_text.text()
    assert app.api.script.sequences == []


def test_turn_over_limit_is_refused_not_cut(app: App) -> None:
    app.ready()
    word = app.window.word
    word.panel.primary.click()
    app.until(lambda: word._recorder)
    marks = figure(0)
    base = 10_000
    for index in range(MAX_REST_FRAMES + 1):
        word._on_tracked(
            TrackedFrame(base + index, 10**6 + index, marks.points, marks.mask, WIDTH, HEIGHT)
        )
    assert "quá dài" in word.error_text.text()
    assert word.panel.turn is Turn.IDLE
    assert app.api.script.sequences == []


def test_video_file_with_unicode_path(app: App, tmp_path: Path) -> None:
    app.ready(camera=False)
    path = tmp_path / "ký hiệu cảm ơn.mp4"
    word = app.window.word
    word.recognize_file(path)
    app.until(lambda: word.card)
    assert app.backend.paths == [path]
    assert len(app.api.script.sequences[0].frames) == app.backend.video_frames


def test_cancel_video_stops_extraction(app: App) -> None:
    app.ready(camera=False)
    app.backend.video_frames, app.backend.video_delay_s = 800, 0.01
    word = app.window.word
    word.recognize_file(Path("a.mp4"))
    app.until(lambda: app.backend.extracted_frames > 3)
    word.panel.cancel.click()
    app.until(lambda: not word._old_files)
    assert app.backend.extracted_frames < 200
    assert app.api.script.sequences == [] and word.stack.currentWidget() is word.empty


def test_long_video_is_refused_early(app: App) -> None:
    app.ready(camera=False)
    app.backend.video_frames = 5000
    word = app.window.word
    word.recognize_file(Path("a.mp4"))
    app.until(lambda: word.stack.currentWidget() is word.error)
    assert "không tự cắt bớt" in word.error_text.text()
    assert app.backend.extracted_frames == MAX_REST_FRAMES + 1


def test_broken_video_reports_reason(app: App) -> None:
    app.ready(camera=False)
    app.backend.error = ValueError("không mở được video: hỏng.mp4")
    word = app.window.word
    word.recognize_file(Path("hỏng.mp4"))
    app.until(lambda: word.stack.currentWidget() is word.error)
    assert "không mở được video: hỏng.mp4" in word.error_text.text()


# Phiên bản API


def test_incompatible_extractor_locks_recognition(app: App) -> None:
    app.api.script.version = version_info(extractor_version="khac")
    app.window.context.check_api()
    app.until(lambda: app.window.context.state is ApiState.INCOMPATIBLE)
    app.window.camera.start()
    app.until(lambda: app.window.camera.state is CameraState.ON)
    assert not app.window.word.panel.primary.isEnabled()
    assert not app.window.word.open_file.isEnabled()
    assert "extractor_version" in app.window.banner.text()
    app.window.word.panel.toggle()
    assert app.window.word.panel.turn is Turn.IDLE


def test_app_opened_before_api_connects_by_itself(
    qtbot: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("apps.desktop.context.RETRY_MS", 200)
    with FakeApi() as other:
        url = other.url
    window = MainWindow(Settings(api_url=url), SyntheticBackend(), SyntheticCamera)
    qtbot.waitUntil(lambda: window.context.state is ApiState.OFFLINE, timeout=8000)
    assert "Không kết nối được API" in window.banner.text()
    with FakeApi(int(url.rsplit(":")[-1])):
        qtbot.waitUntil(lambda: window.context.ready, timeout=8000)
        assert not window.banner.isVisibleTo(window)
        window.close()
    assert window.clean


def test_api_dying_mid_use_updates_status_and_locks(qtbot: Any) -> None:
    with FakeApi() as api:
        app = App(qtbot, api)
        app.ready()
    record(app)
    word = app.window.word
    app.until(lambda: word.stack.currentWidget() is word.error)
    app.until(lambda: app.window.context.state is ApiState.OFFLINE)
    assert not word.panel.primary.isEnabled() and not word.retry.isEnabled()
    app.window.close()
    assert app.window.clean


def test_bundle_change_triggers_recheck(app: App) -> None:
    app.ready()
    app.api.script.version = version_info(bundle_version="demo-2")
    app.api.script.recognize = lambda _: segment(["ăn"], bundle_version="demo-2")
    record(app)
    word = app.window.word
    app.until(lambda: word.stack.currentWidget() is word.error)
    assert "đổi mô hình" in word.error_text.text()
    app.until(lambda: "demo-2" in app.window.bundle.text())
    word.retry.click()
    app.until(lambda: word.card)


# Tab Chuỗi


def start_session(app: App, *words: tuple[list[str], SegmentStatus]) -> None:
    app.api.script.stream_words = list(words)
    app.window.sequence.panel.primary.click()


def test_sequence_cards_sentence_and_confirm(app: App) -> None:
    app.api.script.duplicate_events = True
    app.ready(1)
    tab = app.window.sequence
    start_session(app, (["đi"], ACCEPTED), (["đi"], ACCEPTED), (["đâu", "nhà"], UNCERTAIN))
    app.until(lambda: len(tab.deck.cards) == 3)
    assert tab.panel.turn is Turn.ACTIVE  # thẻ hiện trước khi kết thúc phiên
    assert tab.chain.text() == "đi · đi · ?"
    assert not tab.accept.isEnabled()
    tab._choose(tab.deck.cards[2].card_id, tab.deck.cards[2].candidates[0].label_id)
    assert tab.sentence.text() == "Đi đi đâu?"
    tab.panel.primary.click()
    app.until(lambda: tab.panel.turn is Turn.IDLE)
    tab.accept.click()
    assert tab.history.item(0).text() == "Đi đi đâu?\nChuỗi gốc: đi · đi · đâu"
    assert tab.deck.cards == [] and tab.sentence.text() == ""


def test_manual_edit_is_not_overwritten_by_new_card(app: App) -> None:
    app.ready(1)
    tab = app.window.sequence
    start_session(app, (["ăn"], ACCEPTED), (["cơm"], ACCEPTED))
    app.until(lambda: len(tab.deck.cards) == 1)
    tab.sentence.setText("Ăn nhé")
    tab.sentence.textEdited.emit("Ăn nhé")
    app.until(lambda: len(tab.deck.cards) == 2)
    assert tab.sentence.text() == "Ăn nhé"
    tab.rebuild.click()
    assert tab.sentence.text() == "Ăn cơm."


def test_redo_resets_server_and_replaces_card(app: App) -> None:
    app.api.script.frames_per_segment = 20
    app.ready(1)
    tab = app.window.sequence
    start_session(app, (["ăn"], ACCEPTED), (["uống"], ACCEPTED), (["ngủ"], ACCEPTED))
    app.until(lambda: len(tab.deck.cards) == 1)
    tab._redo(tab.deck.cards[0].card_id)
    app.until(lambda: tab.deck.redo_id is None)
    assert any(isinstance(m, Reset) for m in app.api.script.messages)
    words = tab.deck.words
    assert "ăn" not in words and words[0] in ("uống", "ngủ")


def test_cancel_session_drops_late_cards(app: App) -> None:
    app.ready(1)
    tab = app.window.sequence
    start_session(app, *[([w], ACCEPTED) for w in "abcdefgh"])
    app.until(lambda: len(tab.deck.cards) >= 2)
    tab.panel.cancel.click()
    count = len(tab.deck.cards)
    app.until(lambda: any(isinstance(m, Cancel) for m in app.api.script.messages))
    app.qtbot.wait(200)
    assert len(tab.deck.cards) == count


def test_lost_connection_keeps_cards_and_restarts(app: App) -> None:
    app.api.script.drop_after_segments = 1
    app.ready(1)
    tab = app.window.sequence
    start_session(app, (["ăn"], ACCEPTED))
    app.until(lambda: "Mất kết nối" in tab.status.text())
    assert tab.panel.turn is Turn.IDLE and tab.deck.words == ["ăn"]
    app.api.script.drop_after_segments = None
    start_session(app, (["cơm"], ACCEPTED))
    app.until(lambda: tab.deck.words == ["ăn", "cơm"])


def test_leaving_tab_cancels_session_and_lookup_turns_camera_off(app: App) -> None:
    app.ready(1)
    start_session(app)
    app.until(lambda: app.window.sequence._session)
    app.window.tabs.setCurrentIndex(2)
    assert app.window.sequence.panel.turn is Turn.IDLE
    assert app.window.camera.state is CameraState.OFF
    app.window.tabs.setCurrentIndex(0)
    app.until(lambda: app.window.camera.state is CameraState.ON)


# Tab Tra cứu


def entry(name: str, **more: Any) -> Entry:
    return Entry(
        entry_id=name, label_vi=name, attribution="VieSign", rights_status="chưa xác minh", **more
    )


def found(text: str, word: str, *variants: Entry, kind: str = "exact") -> Match:
    at = text.index(word)
    return Match.model_validate(
        {
            "start": at,
            "end": at + len(word),
            "text": word,
            "label_vi": variants[0].label_vi,
            "match_type": kind,
            "score": 1,
            "needs_confirmation": kind == "semantic",
            "variants": list(variants),
        }
    )


def missing(text: str, word: str) -> UnsupportedPart:
    at = text.index(word)
    return UnsupportedPart(start=at, end=at + len(word), text=word, reason="ngoài từ điển")


def serve(app: App, matches: Callable[[str], list[Match]], *unsupported: str) -> None:
    def lookup(request: LookupRequest) -> LookupResponse:
        text = request.text
        parts = [missing(text, word) for word in unsupported]
        return LookupResponse(
            text=text, matches=matches(text), unsupported_parts=parts, catalog_version="c1"
        )

    app.api.script.lookup = lookup


def search(app: App, text: str) -> None:
    tab = app.window.lookup
    tab.query.setPlainText(text)
    tab.go.click()
    app.until(lambda: tab.parts)


def marked(app: App) -> list[str]:
    return [s.cursor.selectedText() for s in app.window.lookup.query.extraSelections()]


def test_highlight_is_right_after_emoji(app: App) -> None:
    app.ready(2, camera=False)
    serve(app, lambda t: [found(t, "mẹ", entry("mẹ"))], "nhức đầu")
    search(app, "😀🎉 mẹ nhức đầu")
    assert marked(app) == ["mẹ", "nhức đầu"]
    first = app.window.lookup.query.extraSelections()[0]
    assert first.cursor.selectionStart() == 5  # hai emoji chiếm bốn đơn vị UTF-16


def test_semantic_candidate_needs_confirmation(app: App) -> None:
    app.ready(2, camera=False)
    serve(app, lambda t: [found(t, "nhức đầu", entry("đau đầu"), kind="semantic")], "nhức đầu")
    search(app, "nhức đầu")
    tab = app.window.lookup
    assert tab.current is None and tab.detail.currentWidget() is tab.hint
    assert "0 đoạn có ký hiệu, 1 đoạn chưa hỗ trợ" in tab.status.text()
    tab.select(0)
    assert tab.current is None
    tab.confirm(0, tab.parts[0].candidates[0])
    assert tab.entry.word.text() == "đau đầu"
    assert "1 đoạn có ký hiệu, 0 đoạn chưa hỗ trợ" in tab.status.text()
    assert tab.query.toPlainText() == "nhức đầu"  # không tự thay từ
    tab.confirm(0, None)
    assert tab.current is None and "1 đoạn chưa hỗ trợ" in tab.status.text()


@pytest.mark.parametrize("extractor_only", [True, False])
def test_lookup_works_without_usable_model(app: App, extractor_only: bool) -> None:
    app.until(lambda: app.window.context.ready)
    if extractor_only:
        app.api.script.version = version_info(extractor_version="khac")
        state = ApiState.INCOMPATIBLE
    else:
        app.api.script.has_model = False
        state = ApiState.NO_MODEL
    app.window.context.check_api()
    app.until(lambda: app.window.context.state is state)
    app.window.tabs.setCurrentIndex(2)
    serve(app, lambda t: [found(t, "mẹ", entry("mẹ"))])
    search(app, "mẹ")
    assert app.window.lookup.entry.word.text() == "mẹ"


def test_lookup_locked_when_client_is_too_old(app: App) -> None:
    app.until(lambda: app.window.context.ready)
    app.api.script.version = version_info(supported_client_versions=["9.0"])
    app.window.context.check_api()
    app.until(lambda: app.window.context.state is ApiState.INCOMPATIBLE)
    app.window.lookup.query.setPlainText("mẹ")
    assert not app.window.lookup.go.isEnabled()


def test_editing_text_clears_stale_results(app: App) -> None:
    app.ready(2, camera=False)
    serve(app, lambda t: [found(t, "mẹ", entry("mẹ"))])
    search(app, "mẹ")
    app.window.lookup.query.setPlainText("mẹ ơi")
    assert app.window.lookup.parts == [] and marked(app) == []


@pytest.mark.parametrize("suffix", [".mp4", ".webm"])
def test_variant_choice_plays_its_own_clip(app: App, suffix: str) -> None:
    app.api.script.media["b"] = ("video/mp4", clip(suffix, 0.8))
    variants = entry("mẹ"), entry("mẹ 2", region="Hà Nội", video_url="/v1/media/b")
    app.ready(2, camera=False)
    serve(app, lambda t: [found(t, "mẹ", *variants)])
    search(app, "mẹ")
    view = app.window.lookup.entry
    assert view.media.currentWidget() is view.message and "chưa có clip" in view.message.text()
    assert "VieSign" in view.source.text() and "chưa xác minh" in view.rights.text()
    assert view.variants.itemText(0) == "Biến thể 1: nguồn không ghi vùng"
    assert view.variants.itemText(1) == "Biến thể 2: mẹ 2, Hà Nội"
    view.variants.setCurrentIndex(1)
    app.until(lambda: view.player.frames_shown > 3)
    assert view.media.currentWidget() is view.player
    assert view.player.view.image.width() == WIDTH


@pytest.mark.parametrize("status", [403, 404])
def test_missing_clip_falls_back_to_metadata(app: App, status: int) -> None:
    app.ready(2, camera=False)
    serve(app, lambda t: [found(t, "mẹ", entry("mẹ", video_url="/v1/media/khong-co"))])
    search(app, "mẹ")
    view = app.window.lookup.entry
    app.until(lambda: "Không tải được clip" in view.message.text())
    assert not view.show_clip.isVisible() and "VieSign" in view.source.text()


def test_corrupt_clip_reports_decoder_error(app: App) -> None:
    app.api.script.media["x"] = ("video/mp4", b"khong phai video" * 50)
    app.ready(2, camera=False)
    serve(app, lambda t: [found(t, "mẹ", entry("mẹ", video_url="/v1/media/x"))])
    search(app, "mẹ")
    view = app.window.lookup.entry
    app.until(lambda: "Không phát được clip" in view.message.text())


def step_set(*names: str) -> IllustrationSet:
    count = len(names)
    return IllustrationSet(
        illustration_set_version="v1",
        steps=[
            IllustrationStep(
                step_index=i,
                step_count=count,
                description_vi=f"bước {i}",
                image_url=f"/v1/media/{name}",
            )
            for i, name in enumerate(names, 1)
        ],
    )


def test_illustration_steps_in_order_with_ai_note(app: App) -> None:
    for i in (1, 2):
        app.api.script.media[f"s{i}"] = ("image/png", step_image(i))
    steps = step_set("s1", "s2")
    app.ready(2, camera=False)
    serve(app, lambda t: [found(t, "mẹ", entry("mẹ", illustrations=steps), entry("mẹ 2"))])
    search(app, "mẹ")
    view = app.window.lookup.entry
    assert view.media.currentWidget() is view.steps
    app.until(lambda: not view.steps.view.image.isNull())
    assert view.steps.counter.text() == "Bước 1/2" and not view.steps.back.isEnabled()
    view.steps.next.click()
    assert view.steps.text.text() == "bước 2" and not view.steps.next.isEnabled()
    notes = [w.text() for w in view.steps.findChildren(type(view.steps.text))]
    assert AI_NOTE in notes
    view.variants.setCurrentIndex(1)  # biến thể khác không được mượn minh hoạ
    assert view.media.currentWidget() is view.message and not view.show_steps.isVisible()


@pytest.mark.parametrize("broken", [None, b"khong phai anh", step_image(2)[:400]])
def test_broken_step_drops_the_set_and_returns_to_clip(app: App, broken: bytes | None) -> None:
    app.api.script.media |= {
        "c": ("video/mp4", clip(".mp4", 0.8)),
        "s1": ("image/png", step_image(1)),
        "s3": ("image/png", step_image(3)),
    }
    if broken is not None:
        app.api.script.media["s2"] = ("image/png", broken)
    steps = step_set("s1", "s2", "s3")
    app.ready(2, camera=False)
    serve(
        app, lambda t: [found(t, "mẹ", entry("mẹ", video_url="/v1/media/c", illustrations=steps))]
    )
    search(app, "mẹ")
    view = app.window.lookup.entry
    app.until(lambda: view.player.frames_shown > 1)
    view.show_steps.click()
    app.until(lambda: not view.steps.view.image.isNull())
    assert view.steps_problem.isHidden()
    view.steps.next.click()
    app.until(lambda: view.media.currentWidget() is view.player)
    assert view.show_clip.isChecked() and view.show_steps.isHidden()
    assert view.steps_problem.isVisible() and "bỏ cả bộ" in view.steps_problem.text()
    assert not view.steps.available and view.steps.view.image.isNull()
    shown = view.player.frames_shown
    app.until(lambda: view.player.frames_shown > shown)  # clip chạy tiếp, không phải khung đứng

    search(app, "mẹ")  # tra lại thì bộ được thử lại từ đầu
    assert view.steps.available and view.steps_problem.isHidden()


def test_broken_step_while_clip_is_loading_waits_for_clip(app: App) -> None:
    app.api.script.media["c"] = ("video/mp4", clip(".mp4", 0.8))
    app.ready(2, camera=False)
    serve(
        app,
        lambda t: [
            found(t, "mẹ", entry("mẹ", video_url="/v1/media/c", illustrations=step_set("mat")))
        ],
    )
    search(app, "mẹ")
    view = app.window.lookup.entry
    clips: list[bytes] = []
    assert view._task is not None
    view._task.done.disconnect(view._on_clip)  # giữ clip lại tới khi ảnh đã báo hỏng
    view._task.done.connect(clips.append)
    view.show_steps.click()
    app.until(lambda: view.steps_problem.isVisible() and clips)
    assert view.media.currentWidget() is view.message and "Đang tải" in view.message.text()
    view._on_clip(clips[0])
    app.until(lambda: view.player.frames_shown > 1)
    assert view.media.currentWidget() is view.player


@pytest.mark.parametrize(
    ("clip_url", "reason"), [(None, "chưa có clip"), ("/v1/media/khong-co", "Không tải được clip")]
)
def test_broken_step_without_clip_leaves_metadata(
    app: App, clip_url: str | None, reason: str
) -> None:
    app.ready(2, camera=False)
    serve(
        app,
        lambda t: [
            found(t, "mẹ", entry("mẹ", video_url=clip_url, illustrations=step_set("mat"))),
        ],
    )
    search(app, "mẹ")
    view = app.window.lookup.entry
    app.until(lambda: view.steps_problem.isVisible() and reason in view.message.text())
    assert view.media.currentWidget() is view.message
    assert view.show_steps.isHidden() and view.show_clip.isHidden()
    assert "VieSign" in view.source.text() and "chưa xác minh" in view.rights.text()


def test_lookup_network_error_and_length_limit(app: App) -> None:
    app.ready(2, camera=False)
    tab = app.window.lookup
    app.api.script.error = (500, ApiError(code=ErrorCode.INTERNAL, message="x"))
    tab.query.setPlainText("mẹ")
    tab.go.click()
    app.until(lambda: "lỗi nội bộ" in tab.status.text())
    assert tab.go.isEnabled()
    tab.query.setPlainText("a" * 501)
    assert not tab.go.isEnabled() and "500" in tab.status.text()


def test_card_text_is_not_rendered_as_html(app: App) -> None:
    app.ready(2, camera=False)
    serve(app, lambda t: [found(t, "mẹ", entry("<b>mẹ</b>"))])
    search(app, "mẹ")
    card = app.window.lookup.list.findChildren(PartCard)[0]
    assert any("<b>" in w.text() for w in card.findChildren(type(app.window.lookup.status)))
    assert app.window.lookup.entry.word.text() == "<b>mẹ</b>"


def test_player_drops_frames_when_converting_is_slow(qtbot: Any) -> None:
    """Clip 4K: đổi một khung tốn gần hết 33 ms, không bỏ bớt thì khung xếp hàng và app đứng."""

    class SlowFrame:
        converted = 0

        def toImage(self) -> QImage:
            SlowFrame.converted += 1
            time.sleep(0.03)
            return QImage(8, 8, QImage.Format.Format_RGB32)

    player = ClipPlayer()
    qtbot.addWidget(player)
    for _ in range(40):  # 40 khung đã chờ sẵn trong hàng đợi của luồng UI
        player._on_frame(SlowFrame())  # type: ignore[arg-type]
    assert SlowFrame.converted <= 3
    qtbot.wait(60)
    player._on_frame(SlowFrame())  # type: ignore[arg-type]
    assert player.frames_shown == SlowFrame.converted >= 2  # rảnh thì khung mới vẫn hiện


def test_player_clear_releases_clip(qtbot: Any) -> None:
    player = ClipPlayer()
    qtbot.addWidget(player)
    errors: list[str] = []
    player.failed.connect(errors.append)
    player.load(clip(".mp4", 0.5), "clip")
    qtbot.waitUntil(lambda: player.frames_shown > 2, timeout=5000)
    player.clear()
    assert player.view.image.isNull()
    qtbot.wait(100)
    assert errors == []


# Đóng app


def test_closing_during_version_check_does_not_restart_it(
    qtbot: Any, api: FakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("apps.desktop.context.RETRY_MS", 50)
    api.script.version_delay_s = 0.5
    app = App(qtbot, api)
    qtbot.wait(100)
    app.window.close()
    qtbot.wait(300)  # kiểm lại sau khi luồng mạng đã đóng sẽ ném lỗi trong vòng lặp Qt
    assert app.window.clean and app.window.context.state is ApiState.CHECKING


def test_close_in_the_middle_of_everything(qtbot: Any, api: FakeApi) -> None:
    before = set(threading.enumerate())
    app = App(qtbot, api)
    app.ready(1)
    start_session(app)
    app.until(lambda: app.window.sequence._session)
    api.script.delay_s = 1
    app.window.word._send(_sequence(app))
    started = time.monotonic()
    app.window.close()
    assert app.window.clean
    assert time.monotonic() - started < 3
    left = set(threading.enumerate()) - before
    assert not [thread for thread in left if thread.name == "signora-net"]


def _sequence(app: App) -> Any:
    from apps.desktop.capture import TurnRecorder

    recorder = TurnRecorder(WIDTH, HEIGHT, 30)
    marks = figure(0)
    recorder.add(TrackedFrame(4, 100, marks.points, marks.mask, WIDTH, HEIGHT))
    recorder.add(TrackedFrame(9, 260, marks.points, marks.mask, WIDTH, HEIGHT))
    assert recorder.missing == 4
    return recorder.build(app.backend.extractor_version)
