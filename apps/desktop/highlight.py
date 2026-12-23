"""Phân đoạn văn bản tra cứu để tô màu và dựng thẻ. Offset hợp đồng tính theo code point."""

import re
from dataclasses import dataclass
from enum import StrEnum
from itertools import groupby

from signora.contracts.lookup import LookupResponse, Match, UnsupportedPart


class SpanKind(StrEnum):
    PLAIN = "plain"
    SUPPORTED = "supported"
    CONFIRMED = "confirmed"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int
    kind: SpanKind


@dataclass(frozen=True, slots=True)
class LookupCard:
    """Một đoạn gốc: hoặc đã khớp từ điển, hoặc chưa hỗ trợ kèm các ứng viên chờ xác nhận."""

    start: int
    end: int
    text: str
    match: Match | None = None
    reason: str | None = None
    candidates: tuple[Match, ...] = ()


class LookupMismatch(ValueError):
    """Phản hồi không khớp với văn bản đã gửi."""


def utf16_offset(text: str, index: int) -> int:
    """Qt đếm theo đơn vị UTF-16: ký tự ngoài BMP (emoji) chiếm hai đơn vị."""
    return len(text[:index].encode("utf-16-le")) // 2


def check_response(text: str, response: LookupResponse) -> None:
    if response.text != text:
        raise LookupMismatch("API trả kết quả cho văn bản khác")
    parts: list[Match | UnsupportedPart] = [*response.matches, *response.unsupported_parts]
    if any(part.end > len(text) for part in parts):
        raise LookupMismatch("API trả vị trí nằm ngoài văn bản")


def build_cards(response: LookupResponse) -> list[LookupCard]:
    text = response.text
    direct = [m for m in response.matches if not m.needs_confirmation]
    pending = [m for m in response.matches if m.needs_confirmation]
    cards = [LookupCard(m.start, m.end, text[m.start : m.end], match=m) for m in direct]
    for part in response.unsupported_parts:
        mine = [m for m in pending if m.start < part.end and part.start < m.end]
        pending = [m for m in pending if m not in mine]
        cards.append(
            LookupCard(
                part.start,
                part.end,
                text[part.start : part.end],
                reason=part.reason,
                candidates=tuple(mine),
            )
        )
    for (start, end), group in groupby(
        sorted(pending, key=lambda m: (m.start, m.end)), key=lambda m: (m.start, m.end)
    ):
        cards.append(LookupCard(start, end, text[start:end], candidates=tuple(group)))
    cards += _forgotten(text, cards)
    return sorted(cards, key=lambda card: (card.start, card.end))


def _forgotten(text: str, cards: list[LookupCard]) -> list[LookupCard]:
    """Từ mà API không nhắc tới vẫn phải hiện là chưa hỗ trợ, không được lặng lẽ biến mất."""
    covered = [False] * len(text)
    for card in cards:
        covered[card.start : card.end] = [True] * (card.end - card.start)
    masked = "".join(" " if done else char for char, done in zip(text, covered, strict=True))
    return [
        LookupCard(m.start(), m.end(), m.group(), reason="API không trả kết quả cho từ này")
        for m in re.finditer(r"[^\W_](?:[^\W_]|[\u0300-\u036f])*", masked)
    ]


def build_spans(cards: list[LookupCard], length: int, confirmed: dict[int, Match]) -> list[Span]:
    """confirmed: chỉ số thẻ -> ứng viên người dùng đã xác nhận.

    Ứng viên chỉ phủ một phần của đoạn thì phần còn lại vẫn tô là chưa hỗ trợ.
    """
    kinds = [SpanKind.PLAIN] * length
    for index, card in enumerate(cards):
        kind = SpanKind.SUPPORTED if card.match else SpanKind.UNSUPPORTED
        kinds[card.start : card.end] = [kind] * (card.end - card.start)
        if chosen := confirmed.get(index):
            start, end = max(chosen.start, card.start), min(chosen.end, card.end)
            kinds[start:end] = [SpanKind.CONFIRMED] * (end - start)
    spans, position = [], 0
    for kind, group in groupby(kinds):
        size = len(list(group))
        spans.append(Span(position, position + size, kind))
        position += size
    return spans
