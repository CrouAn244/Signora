"""Chuẩn hoá và tách token tiếng Việt, mỗi token giữ vị trí code point trong văn bản gốc.

Token so khớp ở dạng NFC, chữ thường, một kiểu đặt dấu (hoà -> hòa). Dấu không bao giờ bị bỏ
ở dạng này; bản bỏ dấu (fold) chỉ dùng để tìm ứng viên cần xác nhận.
"""

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Literal

NORMALIZER_VERSION = "vi-1"

TokenKind = Literal["word", "number", "symbol"]

# Gạch nối, gạch ngang các loại và gạch dưới: nối hai tiếng của một từ, không ngắt câu.
_JOINERS = frozenset("-_\u2010\u2011\u2012\u2013\u2014")
_SYMBOLS = frozenset("%‰&#@*")  # dấu câu mang nghĩa, phải báo khi không tra được
_ETH = str.maketrans({"ð": "đ", "ɖ": "đ"})  # nhìn giống đ, hay gặp ở văn bản chép lại
_TONE_LATE = re.compile(r"(o)([àáảãạèéẻẽẹ])$|(?<!q)(u)([ỳýỷỹỵ])$")
_TONE_QU = re.compile(r"^q([ùúủũụ])y$")
_IY = re.compile(r"^([bcdđfghklmnprstvxz]+)([yỳýỷỹỵ])$")
_TONES = "\u0300\u0301\u0309\u0303\u0323"


@dataclass(frozen=True, slots=True)
class Token:
    text: str
    start: int
    end: int
    kind: TokenKind
    capitalized: bool = False
    after_break: bool = False  # có dấu câu hoặc xuống dòng giữa token này và token trước
    glued: bool = False  # dính với token trước trong một cụm số (8/3, 5%): không được cắt đôi


@dataclass(frozen=True, slots=True)
class _Cluster:
    text: str
    start: int
    end: int
    upper: bool


def _clusters(source: str) -> Iterator[_Cluster]:
    """Chữ cái + dấu tổ hợp theo sau là một cụm, nhờ vậy NFD ánh xạ đúng về văn bản gốc."""
    index = 0
    while index < len(source):
        start = index
        index += 1
        while index < len(source) and _extends(source[index]):
            index += 1
        raw = source[start:index]
        visible = "".join(c for c in raw if unicodedata.category(c) != "Cf" or c == "\u200b")
        composed = unicodedata.normalize("NFC", visible)
        lowered = (
            unicodedata.normalize("NFC", composed.lower()).translate(_ETH).replace("\u200b", " ")
        )
        yield _Cluster(lowered, start, index, composed != composed.lower())


def _extends(char: str) -> bool:
    category = unicodedata.category(char)
    return category in ("Mn", "Me", "Mc") or (category == "Cf" and char != "\u200b")


def _tone(vowel: str) -> tuple[str, str]:
    parts = unicodedata.normalize("NFD", vowel)
    tone = "".join(c for c in parts if c in _TONES)
    return unicodedata.normalize("NFC", "".join(c for c in parts if c not in _TONES)), tone


def _canonical_tone(word: str) -> str:
    if match := _TONE_QU.match(word):
        return "qu" + unicodedata.normalize("NFC", "y" + _tone(match[1])[1])
    if match := _TONE_LATE.search(word):
        first, second = match[1] or match[3], match[2] or match[4]
        base, tone = _tone(second)
        return word[: match.start()] + unicodedata.normalize("NFC", first + tone) + base
    return word


def tokenize(source: str) -> list[Token]:
    tokens: list[Token] = []
    gap: list[str] = []  # ký tự ngăn cách kể từ token trước
    group: list[_Cluster] = []

    def close() -> None:
        if not group:
            return
        text = "".join(c.text for c in group)
        kind: TokenKind = "symbol"
        if text[0].isalnum():
            kind = "number" if any(c.isdigit() for c in text) else "word"
        separator = "".join(gap)
        previous = tokens[-1] if tokens else None
        glued = previous is not None and _glues(separator, previous, text, kind)
        tokens.append(
            Token(
                _canonical_tone(text) if kind == "word" else text,
                group[0].start,
                group[-1].end,
                kind,
                capitalized=group[0].upper,
                after_break=previous is not None
                and not glued
                and _breaks(separator, previous, kind),
                glued=glued,
            )
        )
        group.clear()
        gap.clear()

    for cluster in _clusters(source):
        head = cluster.text[:1]
        word = head.isalnum()
        symbol = bool(head) and (unicodedata.category(head)[0] == "S" or head in _SYMBOLS)
        minus = head in "-\u2212" and bool(head) and _is_sign(source, cluster)
        if group and (word or symbol) and word != group[-1].text[0].isalnum():
            close()
        if word or symbol or minus:
            group.append(cluster)
        else:
            close()
            gap.append(cluster.text)
    close()
    return _merge_thousands(tokens, source)


def _is_sign(source: str, cluster: _Cluster) -> bool:
    before = source[cluster.start - 1] if cluster.start else " "
    return before.isspace() and source[cluster.end : cluster.end + 1].isdigit()


def _breaks(separator: str, previous: Token, kind: TokenKind) -> bool:
    if "symbol" in (kind, previous.kind):
        return True
    return any(not (c.isspace() or c in _JOINERS) or c in "\n\r" for c in separator)


def _glues(separator: str, previous: Token, text: str, kind: TokenKind) -> bool:
    if separator == "":
        return "number" in (kind, previous.kind)  # 5%, $5, -5
    if len(separator) != 1:
        return False
    if separator in ".,:":
        return text.isdigit() and previous.text.isdigit()
    return separator in "/-\u2013" and "number" in (kind, previous.kind)  # 8/3, 2-3, covid-19


def _merge_thousands(tokens: list[Token], source: str) -> list[Token]:
    """1.000 / 1,000 / 1 000 -> một token 1000; ngày 08/03 -> 8, 3."""
    result: list[Token] = []
    index = 0
    while index < len(tokens):
        stop = index + 1
        # Số đứng ngay trước (0912 345 678) nghĩa là dãy số, không phải nhóm hàng nghìn.
        in_series = (
            index > 0 and tokens[index - 1].kind == "number" and (not tokens[index].after_break)
        )
        while not in_series and stop < len(tokens) and _groups(tokens, index, stop, source):
            stop += 1
        glued_after = stop < len(tokens) and tokens[stop].glued
        # Chỉ gộp trọn cụm: 1.000,5 hay 1.000.5 giữ nguyên chuỗi dính nhau.
        if stop - index > 1 and not tokens[index].glued and not glued_after:
            text = "".join(t.text for t in tokens[index:stop])
            result.append(replace(tokens[index], text=text, end=tokens[stop - 1].end))
            index = stop
            continue
        token = tokens[index]
        in_chain = token.glued or (index + 1 < len(tokens) and tokens[index + 1].glued)
        if in_chain and re.fullmatch(r"0\d", token.text):
            token = replace(token, text=token.text[1])
        result.append(token)
        index += 1
    return result


def _groups(tokens: list[Token], first: int, index: int, source: str) -> bool:
    head, token = tokens[first], tokens[index]
    if not re.fullmatch(r"[1-9]\d{0,2}", head.text) or not re.fullmatch(r"\d{3}", token.text):
        return False
    separator = source[tokens[index - 1].end : token.start]
    return separator in (".", ",", " ", "\u00a0") and (
        separator == source[head.end : tokens[first + 1].start]
    )


def fold(word: str) -> str:
    """Bỏ dấu; phụ âm + y cuối coi như i (kỹ/kĩ). Chỉ dùng cho ứng viên."""
    parts = unicodedata.normalize("NFD", word.replace("đ", "d"))
    plain = "".join(c for c in parts if not unicodedata.combining(c))
    return _IY.sub(r"\1i", plain)


def spelling_variant(word: str) -> str:
    """Giữ thanh điệu, chỉ gộp y/i sau phụ âm: kỹ -> kĩ."""
    if match := _IY.match(word):
        return match[1] + unicodedata.normalize("NFC", "i" + _tone(match[2])[1])
    return word


def unaccented(word: str) -> bool:
    return "đ" not in word and not any(
        unicodedata.combining(c) for c in unicodedata.normalize("NFD", word)
    )
