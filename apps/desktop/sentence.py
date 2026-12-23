"""Ghép câu bằng quy tắc: khoảng trắng, viết hoa đầu câu, dấu câu. Không thêm, bỏ, đổi thứ tự từ."""

import unicodedata
from collections.abc import Sequence

UNKNOWN = "?"
MARKS = (".", "?", "!")

# Chỉ gồm từ hầu như luôn dùng để hỏi. "không", "chưa" bỏ ra vì thường là phủ định.
QUESTION_WORDS = frozenset(
    {
        "ai",
        "gì",
        "cái gì",
        "nào",
        "khi nào",
        "thế nào",
        "như thế nào",
        "đâu",
        "ở đâu",
        "sao",
        "tại sao",
        "vì sao",
        "mấy",
        "bao nhiêu",
        "bao giờ",
        "bao lâu",
        "hả",
    }
)


def _normal(word: str) -> str:
    return " ".join(unicodedata.normalize("NFC", word).replace("_", " ").split())


def raw_chain(words: Sequence[str | None]) -> str:
    """Chuỗi gốc theo thứ tự nhận được; thẻ chưa chắc là ?."""
    return " · ".join(UNKNOWN if word is None else _normal(word) for word in words)


def suggests_question(words: Sequence[str]) -> bool:
    return any(_normal(word).lower() in QUESTION_WORDS for word in words)


def compose(words: Sequence[str], mark: str | None = None) -> str:
    """mark None: tự đề xuất dấu hỏi khi có từ hỏi, còn lại dùng dấu chấm."""
    text = " ".join(filter(None, map(_normal, words)))
    if not text:
        return ""
    if mark is None:
        mark = "?" if suggests_question(words) else "."
    if mark not in MARKS:
        raise ValueError(f"Dấu câu không hỗ trợ: {mark}")
    return text[0].upper() + text[1:] + mark
