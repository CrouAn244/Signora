"""Trạng thái thẻ từ: nhận kết quả đoạn, khử trùng, chọn top-3, làm lại, xoá. Không phụ thuộc Qt."""

from dataclasses import dataclass, field, replace

from signora.contracts.results import Candidate, DataTier, ModelRole, SegmentResult, SegmentStatus

TIER_LABELS: dict[DataTier, str] = {"core_si447": "", "supplemental_low_data": "ít dữ liệu"}
ROLE_LABELS: dict[ModelRole, str] = {"evaluation": "", "app_demo": "demo mở rộng"}


def format_score(score: float) -> str:
    return f"điểm mô hình {score:.2f}".replace(".", ",")


def describe(candidate: Candidate) -> str:
    """Chữ trên nút chọn: từ, nhãn ít dữ liệu nếu có, điểm mô hình."""
    tier = TIER_LABELS[candidate.data_tier]
    return f"{candidate.label_vi} ({f'{tier}, ' if tier else ''}{format_score(candidate.score)})"


@dataclass(frozen=True, slots=True)
class WordCard:
    card_id: int
    result: SegmentResult
    chosen: Candidate | None  # None: chưa chắc, hiển thị "?"
    by_user: bool = False

    @classmethod
    def from_result(cls, card_id: int, result: SegmentResult) -> "WordCard":
        accepted = result.status is SegmentStatus.ACCEPTED
        return cls(card_id, result, result.top_k[0] if accepted else None)

    @property
    def word(self) -> str | None:
        return self.chosen.label_vi if self.chosen else None

    @property
    def candidates(self) -> tuple[Candidate, ...]:
        return tuple(self.result.top_k[:3])

    @property
    def badges(self) -> list[str]:
        labels = [TIER_LABELS[self.chosen.data_tier]] if self.chosen else []
        labels.append(ROLE_LABELS[self.result.model_role])
        return [label for label in labels if label]

    def choose(self, label_id: int) -> "WordCard":
        for candidate in self.candidates:
            if candidate.label_id == label_id:
                return replace(self, chosen=candidate, by_user=True)
        raise ValueError(f"label_id {label_id} không có trong top-3")


@dataclass(slots=True)
class CardDeck:
    """Chuỗi thẻ của một câu. Một câu có thể gồm nhiều phiên (mất mạng rồi nối lại)."""

    cards: list[WordCard] = field(default_factory=list)
    redo_id: int | None = None
    _redo_from: tuple[str | None, int] = (None, 0)
    _session: str | None = None
    _seen: set[tuple[str, int]] = field(default_factory=set)
    _next_id: int = 1

    def open_session(self, session_id: str) -> None:
        self._session = session_id

    def close_session(self) -> None:
        """Sau lệnh này mọi kết quả đến muộn của phiên cũ bị bỏ."""
        self._session = None

    def add(self, result: SegmentResult) -> WordCard | None:
        """Trả thẻ mới hoặc thẻ vừa được làm lại; None nếu trùng hoặc không thuộc phiên đang mở."""
        key = (result.session_id, result.segment_id)
        if result.session_id != self._session or key in self._seen:
            return None
        self._seen.add(key)
        index = self._redo_index(result)
        if index is not None:
            card = WordCard.from_result(self.cards[index].card_id, result)
            self.cards[index] = card
            self.redo_id = None
            return card
        card = WordCard.from_result(self._next_id, result)
        self._next_id += 1
        self.cards.append(card)
        return card

    def _redo_index(self, result: SegmentResult) -> int | None:
        if self.redo_id is None:
            return None
        session, t_ms = self._redo_from
        # Đoạn đã bắt đầu trước lúc bấm "Làm lại" là từ kế tiếp trong câu, không phải lần làm lại.
        if session == result.session_id and result.t_start_ms < t_ms:
            return None
        return self._index(self.redo_id)

    def request_redo(self, card_id: int, now_t_ms: int = 0) -> None:
        self._index(card_id)
        self.redo_id = card_id
        self._redo_from = (self._session, now_t_ms)

    def cancel_redo(self) -> None:
        self.redo_id = None

    def choose(self, card_id: int, label_id: int) -> None:
        index = self._index(card_id)
        self.cards[index] = self.cards[index].choose(label_id)
        if self.redo_id == card_id:
            self.redo_id = None

    def delete(self, card_id: int) -> None:
        del self.cards[self._index(card_id)]
        if self.redo_id == card_id:
            self.redo_id = None

    def clear(self) -> None:
        """Bắt đầu câu mới; giữ _seen để sự kiện phát lại của câu cũ không tạo thẻ."""
        self.cards.clear()
        self.redo_id = None

    @property
    def words(self) -> list[str | None]:
        return [card.word for card in self.cards]

    @property
    def resolved_words(self) -> list[str]:
        return [word for word in self.words if word is not None]

    @property
    def ready(self) -> bool:
        """Đủ điều kiện xác nhận: có thẻ, không còn ?, không chờ làm lại."""
        return bool(self.cards) and None not in self.words and self.redo_id is None

    def _index(self, card_id: int) -> int:
        for index, card in enumerate(self.cards):
            if card.card_id == card_id:
                return index
        raise KeyError(card_id)
