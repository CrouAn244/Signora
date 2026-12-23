import random
import unicodedata
from itertools import pairwise

import pytest

from signora.retrieval.text import fold, spelling_variant, tokenize


def words(source: str) -> list[str]:
    return [t.text for t in tokenize(source)]


@pytest.mark.parametrize(
    ("late", "early"),
    [
        ("hoà", "hòa"),
        ("hoá", "hóa"),
        ("khoẻ", "khỏe"),
        ("loè", "lòe"),
        ("thuỷ", "thủy"),
        ("uỷ", "ủy"),
        ("quý", "qúy"),
        ("HOẢ", "hỏa"),
    ],
)
def test_tone_placement_styles_are_equal(late: str, early: str) -> None:
    assert words(late) == words(early)


@pytest.mark.parametrize("pair", [("hoà", "hoá"), ("ma", "má"), ("bán", "bàn"), ("dá", "đá")])
def test_different_tones_stay_different(pair: tuple[str, str]) -> None:
    assert words(pair[0]) != words(pair[1])


def test_quy_is_not_moved_and_closed_syllables_are_kept() -> None:
    assert words("quý hoàn toán ngoài khuya") == ["quý", "hoàn", "toán", "ngoài", "khuya"]


@pytest.mark.parametrize("form", ["NFC", "NFD"])
def test_offsets_point_into_original_text(form: str) -> None:
    source = unicodedata.normalize(form, "  Trường Đại  học, Huế!")  # type: ignore[arg-type]
    tokens = tokenize(source)
    pieces = [unicodedata.normalize("NFC", source[t.start : t.end]) for t in tokens]
    assert pieces == ["Trường", "Đại", "học", "Huế"]
    assert [t.text for t in tokens] == ["trường", "đại", "học", "huế"]
    assert [t.after_break for t in tokens] == [False, False, False, True]


def test_mixed_and_reordered_combining_marks() -> None:
    # Dấu nặng viết sau dấu mũ, và chữ dựng sẵn + dấu tổ hợp.
    assert words("me\u0302\u0323t") == words("m\u1eb9\u0302t") == words("mệt")


def test_invisible_characters_do_not_split_words() -> None:
    assert words("tự\u200d tin\ufeff") == ["tự", "tin"]
    assert words("tự\u200btin") == ["tự", "tin"]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("10.000", ["10000"]),
        ("10 000", ["10000"]),
        ("1,000,000", ["1000000"]),
        ("08/03", ["8", "3"]),
        ("3,5", ["3", "5"]),
        ("1.0000", ["1", "0000"]),
        ("0912 345 678", ["0912", "345", "678"]),
    ],
)
def test_numbers(source: str, expected: list[str]) -> None:
    assert words(source) == expected


@pytest.mark.parametrize("source", ["8/3", "3,5", "5%", "-5", "$5", "2-3", "covid-19", "1.000,5"])
def test_number_clusters_are_glued(source: str) -> None:
    tokens = tokenize(source)
    assert len(tokens) > 1 and all(t.glued for t in tokens[1:])


def test_punctuation_breaks_but_joiners_do_not() -> None:
    assert [t.after_break for t in tokenize("tự_tin ti-vi, a\nb (c)")] == [
        *[False, False, False, False],
        *[True, True, True],
    ]


def test_fold_and_spelling_variant() -> None:
    assert fold("đường") == "duong"
    assert fold("kỹ") == fold("kĩ") == "ki"
    assert fold("tay") != fold("tai")
    assert spelling_variant("kỹ") == "kĩ" and spelling_variant("tay") == "tay"


def test_random_text_never_loses_letters_or_offsets() -> None:
    rng = random.Random(0)
    alphabet = "aăâđeêoôơuưyỷ ớḗ0123456789 .,/-\u2013%$_\n\u0301\u0323\u0302\u200b\u200d😀İß"
    for _ in range(3000):
        source = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 14)))
        tokens = tokenize(source)
        spans = [(t.start, t.end) for t in tokens]
        assert all(s < e for s, e in spans)
        assert all(a[1] <= b[0] for a, b in pairwise(spans))
        covered = {i for s, e in spans for i in range(s, e)}
        assert all(i in covered for i, c in enumerate(source) if c.isalnum() or c in "%$😀")
