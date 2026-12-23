"""Tab Chuỗi ký hiệu: nhận thẻ qua WebSocket, ghép câu bằng quy tắc, người dùng sửa và xác nhận."""

import uuid
from functools import partial

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QMenu,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from apps.desktop.camera import CameraController
from apps.desktop.capture import TrackedFrame, TurnClock
from apps.desktop.capture_panel import CapturePanel
from apps.desktop.cards import TIER_LABELS, CardDeck, WordCard, describe, format_score
from apps.desktop.context import AppContext
from apps.desktop.sentence import compose, raw_chain, suggests_question
from apps.desktop.stream import Failed, Notice, Opened, StreamEvent, StreamSession
from apps.desktop.widgets import FlowLayout, badge_row, button, clear_layout, label, named
from signora.contracts.results import Candidate, SegmentResult, SegmentStatus
from signora.contracts.stream import Closed, Start

AUTO = "Tự gợi ý"


class CardWidget(QFrame):
    choose = Signal(int, int)
    redo = Signal(int)
    delete = Signal(int)

    def __init__(self, card: WordCard, *, redoing: bool) -> None:
        super().__init__()
        self.setObjectName("card")
        self.card_id = card.card_id
        self.setFixedWidth(212)
        unknown = card.word is None
        self.setProperty("state", "redo" if redoing else "unknown" if unknown else "")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 10)
        layout.setSpacing(5)
        layout.addWidget(label(card.word or "?", "cardWord"))
        if redoing:
            layout.addWidget(label("Đang chờ bạn ra dấu lại", "muted"))
        elif card.chosen:
            note = format_score(card.chosen.score)
            layout.addWidget(label("bạn đã chọn" if card.by_user else note, "score"))
        elif card.result.status is SegmentStatus.INVALID_INPUT:
            layout.addWidget(label(card.result.reason or "Đoạn không dùng được", "muted"))
        else:
            layout.addWidget(label("Chưa chắc, hãy chọn:", "muted"))
            for candidate in card.candidates:
                layout.addWidget(self._candidate(candidate))
        for badge in card.badges:
            layout.addWidget(badge_row([badge]))
        layout.addStretch()
        actions = QHBoxLayout()
        actions.setSpacing(5)
        if card.chosen and card.candidates:
            change = button("Đổi", lambda: None, "small")
            menu = QMenu(change)
            for candidate in card.candidates:
                action = QAction(describe(candidate), menu)
                action.triggered.connect(
                    lambda _checked=False, c=candidate: self.choose.emit(self.card_id, c.label_id)
                )
                menu.addAction(action)
            change.setMenu(menu)
            actions.addWidget(change)
        redo_text = "Thôi" if redoing else "Làm lại"
        actions.addWidget(button(redo_text, lambda: self.redo.emit(self.card_id), "small"))
        actions.addWidget(button("Xoá", lambda: self.delete.emit(self.card_id), "small"))
        actions.addStretch()
        layout.addLayout(actions)

    def _candidate(self, candidate: Candidate) -> QWidget:
        tier = TIER_LABELS[candidate.data_tier]
        name = f"{candidate.label_vi}, {tier}" if tier else candidate.label_vi
        text = f"{name} ({candidate.score:.2f})".replace(".", ",")
        pick = button(text, partial(self.choose.emit, self.card_id, candidate.label_id), "small")
        pick.setToolTip(describe(candidate))
        return pick


class SequenceTab(QWidget):
    _event = Signal(object, object)  # (phiên, sự kiện), phát từ luồng mạng

    def __init__(self, context: AppContext, camera: CameraController) -> None:
        super().__init__()
        self.setObjectName("page")
        self._context = context
        self._camera = camera
        self.deck = CardDeck()
        self._session: StreamSession | None = None
        self._old: list[StreamSession] = []
        self._waiting = False  # đã qua đếm ngược, chờ frame đầu để biết kích thước ảnh
        self._clock = TurnClock()
        self._mark: str | None = None
        self._edited = False
        self._follow = False
        self._event.connect(self._on_event)

        self.panel = CapturePanel(context, camera, "Bắt đầu phiên", "Kết thúc phiên")
        self.panel.started.connect(self._on_started)
        self.panel.finished.connect(self._on_finished)
        self.panel.aborted.connect(self._on_aborted)
        camera.tracked.connect(self._on_tracked)

        self.status = label("", "muted")
        self.cards = named(QWidget(), "flow")
        self._flow = FlowLayout(self.cards)
        self.scroller = QScrollArea(widgetResizable=True)
        self.scroller.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroller.setWidget(self.cards)
        self.scroller.verticalScrollBar().rangeChanged.connect(self._on_range)
        self.chain = label("", "chain")
        self.sentence = named(QLineEdit(), "sentence")
        self.sentence.setPlaceholderText("Câu ghép từ các thẻ sẽ hiện ở đây")
        self.sentence.textEdited.connect(self._on_edited)
        self.note = label("", "muted")
        self.rebuild = button("Ghép lại từ chuỗi", self._rebuild, "small")
        self.accept = button("Xác nhận câu", self.confirm, "primary")
        self.clear = button("Xoá hết thẻ", self._clear, "small")
        self.history = QListWidget()
        self.history.setWordWrap(True)
        self.history.setMinimumHeight(110)
        self.history.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)

        marks = QHBoxLayout()
        marks.setSpacing(6)
        marks.addWidget(label("Dấu câu", "muted", wrap=False))
        self.marks = QButtonGroup(self)
        for index, text in enumerate((AUTO, ".", "?", "!")):
            option = button(text, partial(self._set_mark, text), "small")
            option.setCheckable(True)
            option.setChecked(index == 0)
            self.marks.addButton(option, index)
            marks.addWidget(option)
        marks.addStretch()
        marks.addWidget(self.rebuild)
        marks.addSpacing(18)
        marks.addWidget(self.accept)

        deck = named(QFrame(), "panel")
        upper = QVBoxLayout(deck)
        upper.setContentsMargins(18, 12, 18, 12)
        upper.setSpacing(6)
        heading = QHBoxLayout()
        heading.addWidget(label("Thẻ từ", "title", wrap=False))
        heading.addStretch()
        heading.addWidget(self.clear)
        upper.addLayout(heading)
        upper.addWidget(self.status)
        upper.addWidget(self.scroller, 1)

        compose_box = named(QFrame(), "panel")
        lower = QVBoxLayout(compose_box)
        lower.setContentsMargins(18, 10, 18, 12)
        lower.setSpacing(6)
        origin = QHBoxLayout()
        origin.setSpacing(14)
        origin.addWidget(label("Chuỗi gốc", "title", wrap=False))
        origin.addWidget(self.chain, 1)
        lower.addLayout(origin)
        lower.addWidget(self.sentence)
        lower.addWidget(self.note)
        lower.addLayout(marks)

        past = named(QFrame(), "panel")
        log = QVBoxLayout(past)
        log.setContentsMargins(18, 10, 18, 12)
        log.addWidget(label("Câu đã xác nhận", "title"))
        log.addWidget(self.history, 1)

        top = QHBoxLayout()
        top.setSpacing(16)
        top.addWidget(self.panel, 10)
        top.addWidget(deck, 13)
        bottom = QHBoxLayout()
        bottom.setSpacing(16)
        bottom.addWidget(compose_box, 15)
        bottom.addWidget(past, 8)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(14)
        layout.addLayout(top, 1)
        layout.addLayout(bottom)
        self._say("Ra dấu từng từ, nghỉ tay một nhịp giữa hai từ. Mỗi từ hiện ngay thành một thẻ.")
        self._refresh()

    # Phiên

    def _on_started(self) -> None:
        if not self._context.ready:  # API mất trong lúc đếm ngược
            self.panel.set_idle()
            self._say("Mất kết nối API trước khi bắt đầu phiên.", "error")
            return
        self._waiting = True
        self._clock = TurnClock()
        self._say("Đang nối tới API…")

    def _on_tracked(self, frame: TrackedFrame) -> None:
        if self._waiting:
            self._open(frame)
        if self._session is not None:
            self._session.push(self._clock.convert(frame))

    def _open(self, frame: TrackedFrame) -> None:
        self._waiting = False
        session_id = uuid.uuid4().hex
        start = Start(
            session_id=session_id,
            fps_nominal=self._camera.fps,
            width=frame.width,
            height=frame.height,
        )
        self.deck.open_session(session_id)
        self._session = StreamSession(
            self._context.network,
            self._context.settings,
            self._context.hello(),
            start,
            lambda event: self._event.emit(session_id, event),
        )

    def _on_event(self, session_id: str, event: StreamEvent) -> None:
        if self._session is None or session_id != self._session.session_id:
            return
        match event:
            case Opened():
                self._say("Đang nhận. Nghỉ tay một nhịp sau mỗi từ.")
            case SegmentResult():
                if self.deck.add(event):
                    self._refresh(scroll=True)
            case Notice(error=error):
                self._say(error.message)
            case Failed(error=error):
                self._close_session()
                self.panel.set_idle()
                self._context.report(error)
                self._say(error.message, "error")
            case Closed(missing_frames=missing):
                dropped = self._session.dropped
                self._close_session()
                self.panel.set_idle()
                lost = max(missing, dropped)
                extra = f" Có {lost} khung hình bị bỏ vì máy xử lý không kịp." if lost else ""
                self._say("Phiên đã kết thúc." + extra)

    def _on_finished(self) -> None:
        if self._session is None:
            self._waiting = False
            self.panel.set_idle()
            self._say("Phiên kết thúc trước khi có khung hình nào.")
            return
        self._say("Đang chốt từ cuối…")
        self._session.end()

    def _on_aborted(self, reason: str) -> None:
        self._waiting = False
        if self._session is not None:
            self._session.cancel()
        self._close_session()
        self._say(
            reason or "Đã huỷ phiên. Từ đang ra dấu dở bị bỏ, các thẻ đã có vẫn giữ.",
            "error" if reason else "muted",
        )

    def _close_session(self) -> None:
        self.deck.close_session()
        if self._session is not None:
            # Giữ tham chiếu tới khi kết nối đóng hẳn.
            self._old = [s for s in self._old if not s.closed] + [self._session]
            self._session = None

    # Thẻ và câu

    def _refresh(self, *, scroll: bool = False) -> None:
        clear_layout(self._flow)
        for card in self.deck.cards:
            widget = CardWidget(card, redoing=card.card_id == self.deck.redo_id)
            widget.choose.connect(self._choose)
            widget.redo.connect(self._redo)
            widget.delete.connect(self._delete)
            self._flow.addWidget(widget)
        self.chain.setText(raw_chain(self.deck.words) or "Chưa có thẻ nào.")
        if not self._edited:
            self.sentence.setText(compose(self.deck.resolved_words, self._mark))
        self._refresh_note()
        self._follow = scroll

    def _on_range(self, _low: int, high: int) -> None:
        if self._follow:  # có thẻ mới: cuộn theo khi bố cục đã tính xong chiều cao
            self.scroller.verticalScrollBar().setValue(high)

    def _refresh_note(self) -> None:
        unknown = self.deck.words.count(None)
        if unknown:
            note = f"Còn {unknown} thẻ chưa chắc: chọn từ, làm lại hoặc xoá thì mới xác nhận được."
        elif self.deck.redo_id is not None:
            note = "Đang chờ làm lại một thẻ."
        elif self._edited:
            note = "Câu đã sửa tay nên không tự cập nhật theo thẻ."
        elif self._mark is None and suggests_question(self.deck.resolved_words):
            note = "Có từ để hỏi nên gợi ý dấu ?. Bạn có thể đổi."
        else:
            note = ""
        self.note.setText(note)
        self.rebuild.setVisible(self._edited)
        self.clear.setEnabled(bool(self.deck.cards))
        self.accept.setEnabled(self.deck.ready and bool(self.sentence.text().strip()))

    def _choose(self, card_id: int, label_id: int) -> None:
        self.deck.choose(card_id, label_id)
        self._refresh()

    def _redo(self, card_id: int) -> None:
        if self.deck.redo_id == card_id:
            self.deck.cancel_redo()
        else:
            self.deck.request_redo(card_id, self._clock.last_t_ms)
            if self._session is not None:
                self._session.reset()  # bỏ động tác đang dở để lần làm lại bắt đầu sạch
            else:
                self._say("Bấm Bắt đầu phiên rồi ra dấu lại từ đó.")
        self._refresh()

    def _delete(self, card_id: int) -> None:
        self.deck.delete(card_id)
        self._refresh()

    def _clear(self) -> None:
        self.deck.clear()
        self._rebuild()

    def _set_mark(self, text: str) -> None:
        self._mark = None if text == AUTO else text
        if self._edited:  # giữ phần đã sửa tay, chỉ đổi dấu cuối
            body = self.sentence.text().rstrip(" .?!")
            self.sentence.setText(body + (self._mark or ""))
        self._refresh()

    def _on_edited(self, _text: str) -> None:
        self._edited = True
        self._refresh_note()

    def _rebuild(self) -> None:
        self._edited = False
        self._refresh()

    def confirm(self) -> None:
        if not self.accept.isEnabled():
            return
        text = self.sentence.text().strip()
        self.history.addItem(f"{text}\nChuỗi gốc: {raw_chain(self.deck.words)}")
        self.history.scrollToBottom()
        self.deck.clear()
        self._mark = None
        self.marks.button(0).setChecked(True)
        self._rebuild()

    def _say(self, text: str, name: str = "muted") -> None:
        self.status.setText(text)
        if self.status.objectName() != name:
            self.status.setObjectName(name)
            self.status.style().unpolish(self.status)
            self.status.style().polish(self.status)

    def leave(self) -> None:
        self.panel.abort()

    def shutdown(self) -> None:
        self.leave()
        for session in self._old:
            session.wait(1)
