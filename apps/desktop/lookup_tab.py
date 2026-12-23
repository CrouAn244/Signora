"""Tab Tra cứu: tô phần chưa hỗ trợ, thẻ theo đoạn gốc, người dùng xác nhận ứng viên gợi ý."""

from functools import partial

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QMouseEvent, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QPlainTextEdit,
    QScrollArea,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from apps.desktop import theme
from apps.desktop.context import ApiState, AppContext, NetTask
from apps.desktop.entry_view import EntryView
from apps.desktop.highlight import (
    LookupCard,
    LookupMismatch,
    SpanKind,
    build_cards,
    build_spans,
    check_response,
    utf16_offset,
)
from apps.desktop.net import ClientError
from apps.desktop.widgets import button, clear_layout, label, named, set_state
from signora.contracts.lookup import MAX_LOOKUP_TEXT, LookupResponse, Match
from signora.contracts.results import ErrorCode

KIND_NAMES = {
    "exact": "khớp từ điển",
    "longest": "khớp cụm dài nhất trong từ điển",
    "bm25": "gợi ý theo từ khoá",
    "semantic": "gợi ý theo nghĩa gần",
}
COLOURS = {
    SpanKind.SUPPORTED: theme.ACCENT_SOFT,
    SpanKind.CONFIRMED: theme.GOOD_SOFT,
    SpanKind.UNSUPPORTED: theme.STOP_SOFT,
}
INTRO = (
    "Nhập từ hoặc cụm từ rồi bấm Tra cứu.\n\n"
    "Signora tìm ký hiệu cho từng từ, không dịch cả câu. "
    "Phần chưa có ký hiệu được tô đỏ và giữ nguyên, không tự thay bằng từ khác."
)


class QueryEdit(QPlainTextEdit):
    submitted = Signal()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        enter = event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        if enter and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.submitted.emit()
        else:
            super().keyPressEvent(event)


class PartCard(QFrame):
    selected = Signal(int)
    confirmed = Signal(int, object)  # ứng viên, hoặc None để bỏ xác nhận

    def __init__(self, index: int, card: LookupCard, chosen: Match | None) -> None:
        super().__init__()
        self.setObjectName("card")
        self.index = index
        self.openable = card.match is not None or chosen is not None
        state = "" if card.match else "confirmed" if chosen else "missing"
        self.setProperty("state", state)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 8, 14, 10)
        layout.setSpacing(4)
        layout.addWidget(label(card.text, "cardWord"))
        if card.match:
            layout.addWidget(label(f"{card.match.label_vi}: {KIND_NAMES[card.match.match_type]}"))
            layout.addWidget(label(f"{len(card.match.variants)} biến thể", "muted"))
        elif chosen:
            layout.addWidget(label(f"Bạn đã chọn ký hiệu “{chosen.label_vi}” cho đoạn này."))
            undo = button("Bỏ chọn", lambda: self.confirmed.emit(index, None), "small")
            layout.addWidget(undo, alignment=Qt.AlignmentFlag.AlignLeft)
        else:
            layout.addWidget(label(f"Chưa hỗ trợ: {card.reason or 'chưa có trong từ điển'}"))
            if card.candidates:
                layout.addWidget(label("Có thể bạn muốn tra, chưa chắc cùng nghĩa:", "muted"))
            for candidate in card.candidates:
                pick = button(
                    f"Dùng “{candidate.label_vi}”",
                    partial(self.confirmed.emit, index, candidate),
                    "small",
                )
                row = QHBoxLayout()
                row.addWidget(pick)
                row.addWidget(label(KIND_NAMES[candidate.match_type], "muted"), 1)
                layout.addLayout(row)
        if self.openable:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setFocusPolicy(Qt.FocusPolicy.TabFocus)

    def mousePressEvent(self, _event: QMouseEvent) -> None:
        if self.openable:
            self.selected.emit(self.index)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        keys = (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space)
        if self.openable and event.key() in keys:
            self.selected.emit(self.index)
        else:
            super().keyPressEvent(event)


class LookupTab(QWidget):
    def __init__(self, context: AppContext) -> None:
        super().__init__()
        self.setObjectName("page")
        self._context = context
        self._task: NetTask | None = None
        self._response: LookupResponse | None = None
        self.parts: list[LookupCard] = []
        self.chosen: dict[int, Match] = {}
        self.current: int | None = None

        self.query = named(QueryEdit(), "query")
        self.query.setPlaceholderText("Ví dụ: tôi muốn uống nước")
        self.query.setFixedHeight(72)
        self.query.setTabChangesFocus(True)
        self.query.submitted.connect(self.search)
        self.query.textChanged.connect(self._on_text)
        self.go = button("Tra cứu", self.search, "primary")
        self.status = label("", "muted")

        self.list = named(QWidget(), "flow")
        self._list = QVBoxLayout(self.list)
        self._list.setContentsMargins(0, 0, 6, 0)
        self._list.setSpacing(8)
        scroll = QScrollArea(widgetResizable=True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(self.list)
        self.entry = EntryView(context)
        self.hint = label(INTRO, "muted")
        self.hint.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.detail = QStackedWidget()
        self.detail.addWidget(self.hint)
        self.detail.addWidget(self.entry)

        top = QHBoxLayout()
        top.setSpacing(12)
        top.addWidget(self.query, 1)
        top.addWidget(self.go)
        panel = named(QFrame(), "panel")
        inner = QVBoxLayout(panel)
        inner.setContentsMargins(20, 12, 20, 14)
        inner.addWidget(self.detail)
        bottom = QHBoxLayout()
        bottom.setSpacing(18)
        bottom.addWidget(scroll, 9)
        bottom.addWidget(panel, 13)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(10)
        layout.addLayout(top)
        layout.addWidget(self.status)
        layout.addLayout(bottom, 1)
        context.api_changed.connect(self._refresh_button)
        self._reset("")

    def search(self) -> None:
        if not self.go.isEnabled():
            return
        text = self.query.toPlainText()
        self._reset("Đang tra cứu…")
        self._task = self._context.run(self._context.client.lookup(text))
        self._task.done.connect(self._on_response)
        self._task.failed.connect(self._on_failed)
        self._refresh_button()

    def _on_text(self) -> None:
        # Đổi định dạng tô màu không đổi văn bản, nên chỉ xoá kết quả khi chữ thật sự khác.
        if self._response is None or self.query.toPlainText() != self._response.text:
            self._reset("")

    def _reset(self, status: str) -> None:
        if self._task:
            self._task.cancel()
            self._task = None
        self._response = None
        self.parts, self.chosen, self.current = [], {}, None
        self.entry.clear()
        self.hint.setText(INTRO)
        self.detail.setCurrentWidget(self.hint)
        self.query.setExtraSelections([])
        clear_layout(self._list)
        self._say(status)
        self._refresh_button()

    def _refresh_button(self) -> None:
        text = self.query.toPlainText()
        reachable = self._context.lookup_ready
        fits = len(text) <= MAX_LOOKUP_TEXT
        self.go.setEnabled(bool(text.strip()) and fits and reachable and self._task is None)
        if not fits:
            self._say(f"Văn bản dài quá {MAX_LOOKUP_TEXT} ký tự.", "error")
        elif self._context.state is ApiState.OFFLINE:
            self._say("Chưa kết nối được API nên chưa tra cứu được.", "error")
        elif self._context.state is ApiState.INCOMPATIBLE and not reachable:
            self._say("API không cùng phiên bản với app nên tra cứu bị khoá.", "error")

    def _on_response(self, response: LookupResponse) -> None:
        self._task = None
        try:
            check_response(self.query.toPlainText(), response)
        except LookupMismatch as error:
            self._reset("")
            self._say(f"{error}. Hãy thử lại.", "error")
            return
        self._response = response
        self.parts = build_cards(response)
        self._refresh()
        self._refresh_button()
        first = next((i for i, part in enumerate(self.parts) if part.match), None)
        if first is not None:
            self.select(first)
        elif self.parts:
            self.hint.setText("Không có đoạn nào khớp từ điển. Xem gợi ý ở từng thẻ bên trái.")
        else:
            self.hint.setText("Không tìm thấy từ nào để tra trong văn bản này.")

    def _on_failed(self, error: ClientError) -> None:
        self._task = None
        self._context.report(error)
        waiting = error.code is ErrorCode.NOT_READY
        text = "Danh mục tra cứu chưa sẵn sàng. Hãy thử lại sau vài giây."
        self._say(text if waiting else error.message, "error")
        self._refresh_button()

    def _refresh(self) -> None:
        assert self._response is not None
        clear_layout(self._list)
        for index, part in enumerate(self.parts):
            card = PartCard(index, part, self.chosen.get(index))
            card.selected.connect(self.select)
            card.confirmed.connect(self.confirm)
            set_state(card, selected=index == self.current)
            self._list.addWidget(card)
        self._list.addStretch()
        self._paint()
        missing = sum(p.match is None and i not in self.chosen for i, p in enumerate(self.parts))
        found = len(self.parts) - missing
        summary = f"{found} đoạn có ký hiệu, {missing} đoạn chưa hỗ trợ (tô đỏ)."
        self._say(f"{summary} Danh mục tra cứu: {self._response.catalog_version}.")

    def _paint(self) -> None:
        assert self._response is not None
        text = self._response.text
        selections = []
        for span in build_spans(self.parts, len(text), self.chosen):
            if span.kind not in COLOURS:
                continue
            style = QTextCharFormat()
            style.setBackground(QColor(COLOURS[span.kind]))
            if span.kind is SpanKind.UNSUPPORTED:  # không chỉ dựa vào màu
                style.setUnderlineStyle(QTextCharFormat.UnderlineStyle.WaveUnderline)
                style.setUnderlineColor(QColor(theme.STOP))
            cursor = QTextCursor(self.query.document())
            cursor.setPosition(utf16_offset(text, span.start))
            cursor.setPosition(utf16_offset(text, span.end), QTextCursor.MoveMode.KeepAnchor)
            selection = QTextEdit.ExtraSelection()
            selection.cursor = cursor
            selection.format = style
            selections.append(selection)
        self.query.setExtraSelections(selections)

    def select(self, index: int) -> None:
        part = self.parts[index]
        match = part.match or self.chosen.get(index)
        if match is None:
            return
        self.current = index
        for card in self.list.findChildren(PartCard):
            set_state(card, selected=card.index == index)
        origin = f"Cho đoạn “{part.text}”, {KIND_NAMES[match.match_type]}"
        self.entry.show_match(match, origin)
        self.detail.setCurrentWidget(self.entry)

    def confirm(self, index: int, candidate: Match | None) -> None:
        if candidate is None:
            self.chosen.pop(index, None)
            if self.current == index:
                self.current = None
                self.entry.clear()
                self.hint.setText("Chọn một thẻ bên trái để xem ký hiệu.")
                self.detail.setCurrentWidget(self.hint)
        else:
            self.chosen[index] = candidate
        self._refresh()
        if candidate is not None:
            self.select(index)

    def _say(self, text: str, name: str = "muted") -> None:
        self.status.setText(text)
        self.status.setObjectName(name)
        set_state(self.status)

    def leave(self) -> None:
        self.entry.player.player.pause()

    def shutdown(self) -> None:
        self._reset("")
