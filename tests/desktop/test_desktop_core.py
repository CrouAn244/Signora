"""Lõi không Qt: ghép câu, thẻ từ, toạ độ, tô sáng, thư mục làm việc."""

import os
from pathlib import Path

import pytest

from apps.desktop.cards import CardDeck, format_score
from apps.desktop.config import Settings, ensure_ascii_cwd
from apps.desktop.geometry import LEFT_EDGES, RIGHT_EDGES, Letterbox
from apps.desktop.highlight import (
    LookupMismatch,
    SpanKind,
    build_cards,
    build_spans,
    check_response,
    utf16_offset,
)
from apps.desktop.sentence import compose, raw_chain, suggests_question
from signora.contracts.codec import LEFT_HAND_SLICE, RIGHT_HAND_SLICE
from signora.contracts.lookup import Entry, LookupResponse, Match, MatchType, UnsupportedPart
from signora.contracts.results import SegmentStatus
from tests.desktop.fake_api import segment


@pytest.mark.parametrize(
    ("words", "mark", "expected"),
    [
        ([], None, ""),
        (["tôi", "muốn", "uống"], None, "Tôi muốn uống."),
        (["bệnh_viện", "ở", "đâu"], None, "Bệnh viện ở đâu?"),
        (["đi", "đi"], None, "Đi đi."),
        (["bạn", "khỏe", "không"], None, "Bạn khỏe không."),
        (["bạn", "khỏe", "không"], "?", "Bạn khỏe không?"),
        (["Hà Nội", "đẹp"], "!", "Hà Nội đẹp!"),
    ],
)
def test_compose(words: list[str], mark: str | None, expected: str) -> None:
    assert compose(words, mark) == expected


def test_question_word_matches_whole_word_only() -> None:
    assert suggests_question(["Ai"])
    assert suggests_question(["a", "tại sao"])
    assert not suggests_question(["hai", "sao biển", "không"])


def test_decomposed_unicode_still_suggests_question() -> None:
    assert compose(["gi\u0300"]) == "Gì?"


def test_compose_rejects_unknown_mark() -> None:
    with pytest.raises(ValueError, match="Dấu câu"):
        compose(["a"], ";")


def test_raw_chain_keeps_order_and_unknown() -> None:
    assert raw_chain(["đi", None, "đi"]) == "đi · ? · đi"


def deck(session: str = "s1") -> CardDeck:
    value = CardDeck()
    value.open_session(session)
    return value


def test_repeated_sign_makes_two_cards_but_repeated_event_does_not() -> None:
    cards = deck()
    assert cards.add(segment(["đi"], segment_id=0))
    assert cards.add(segment(["đi"], segment_id=1))
    assert cards.add(segment(["đi"], segment_id=1)) is None
    assert cards.words == ["đi", "đi"]


def test_same_segment_id_in_new_session_is_a_new_card() -> None:
    cards = deck()
    cards.add(segment(["đi"], segment_id=0))
    cards.open_session("s2")
    assert cards.add(segment(["học"], session_id="s2", segment_id=0))
    assert cards.add(segment(["cũ"], session_id="s1", segment_id=5)) is None
    assert cards.words == ["đi", "học"]


def test_late_result_after_close_is_dropped() -> None:
    cards = deck()
    cards.close_session()
    assert cards.add(segment(["đi"])) is None
    assert cards.cards == []


def test_replayed_event_after_clear_is_dropped() -> None:
    cards = deck()
    cards.add(segment(["đi"], segment_id=3))
    cards.clear()
    assert cards.add(segment(["đi"], segment_id=3)) is None


def test_uncertain_card_needs_choice_from_top3() -> None:
    cards = deck()
    card = cards.add(segment(["đi", "học", "ăn*", "ngủ"], status=SegmentStatus.UNCERTAIN))
    assert card is not None
    assert card.word is None
    assert not cards.ready
    assert [c.label_vi for c in card.candidates] == ["đi", "học", "ăn"]
    with pytest.raises(ValueError, match="top-3"):
        cards.choose(card.card_id, card.result.top_k[3].label_id)
    cards.choose(card.card_id, card.candidates[2].label_id)
    assert cards.words == ["ăn"]
    assert cards.cards[0].badges == ["ít dữ liệu", "demo mở rộng"]
    assert cards.ready


def test_redo_replaces_in_place_and_ignores_segment_already_in_progress() -> None:
    cards = deck()
    first = cards.add(segment(["đi"], segment_id=0, t_end_ms=500))
    cards.add(segment(["học"], segment_id=1, t_start_ms=600, t_end_ms=900))
    assert first is not None
    cards.request_redo(first.card_id, now_t_ms=1500)
    assert not cards.ready
    cards.add(segment(["ăn"], segment_id=2, t_start_ms=1200, t_end_ms=1600))
    assert cards.words == ["đi", "học", "ăn"]
    redone = cards.add(segment(["về"], segment_id=3, t_start_ms=2000, t_end_ms=2500))
    assert redone is not None and redone.card_id == first.card_id
    assert cards.words == ["về", "học", "ăn"]
    assert cards.redo_id is None


def test_redo_in_new_session_uses_first_segment() -> None:
    cards = deck()
    card = cards.add(segment(["đi"], t_end_ms=9000))
    assert card is not None
    cards.request_redo(card.card_id, now_t_ms=9500)
    cards.open_session("s2")
    cards.add(segment(["về"], session_id="s2"))
    assert cards.words == ["về"]


def test_deleting_card_waiting_for_redo_does_not_swallow_next() -> None:
    cards = deck()
    card = cards.add(segment(["đi"]))
    assert card is not None
    cards.request_redo(card.card_id)
    cards.delete(card.card_id)
    cards.add(segment(["về"], segment_id=1))
    assert cards.words == ["về"]


def test_score_is_called_model_score() -> None:
    assert format_score(0.873) == "điểm mô hình 0,87"


def test_letterbox_maps_corners_with_bars_and_mirror() -> None:
    wide = Letterbox.fit(640, 480, 1000, 480)
    assert (wide.left, wide.top, wide.width, wide.height) == (180, 0, 640, 480)
    assert wide.map(0.25, 0.5, mirrored=False) == (340, 240)
    assert wide.map(0.25, 0.5, mirrored=True) == (660, 240)
    tall = Letterbox.fit(1920, 1080, 960, 1000)
    assert (tall.left, tall.top, tall.width, tall.height) == (0, 230, 960, 540)
    assert tall.map(1, 1, mirrored=True) == (0, 770)


def test_hand_edges_stay_inside_their_hand() -> None:
    left = {i for edge in LEFT_EDGES for i in edge}
    right = {i for edge in RIGHT_EDGES for i in edge}
    assert left == set(range(LEFT_HAND_SLICE.start, LEFT_HAND_SLICE.stop))
    assert right == set(range(RIGHT_HAND_SLICE.start, RIGHT_HAND_SLICE.stop))


ENTRY = Entry(entry_id="e", label_vi="x", attribution="VieSign", rights_status="chưa xác minh")


def match(start: int, end: int, kind: MatchType = "exact", label: str = "x") -> Match:
    return Match(
        start=start,
        end=end,
        text="t",
        label_vi=label,
        match_type=kind,
        score=1,
        needs_confirmation=kind in ("bm25", "semantic"),
        variants=[ENTRY],
    )


def response(text: str, matches: list[Match], missing: list[tuple[int, int]]) -> LookupResponse:
    parts = [
        UnsupportedPart(start=a, end=b, text=text[a:b], reason="chưa có trong từ điển")
        for a, b in missing
    ]
    return LookupResponse(text=text, matches=matches, unsupported_parts=parts, catalog_version="c1")


def test_cards_follow_text_order_and_attach_candidates() -> None:
    text = "xe máy hỏng nặng"
    reply = response(text, [match(7, 11, "semantic", "hư"), match(0, 6)], [(7, 16)])
    cards = build_cards(reply)
    assert [(c.text, bool(c.match), len(c.candidates)) for c in cards] == [
        ("xe máy", True, 0),
        ("hỏng nặng", False, 1),
    ]
    before = build_spans(cards, len(text), {})
    assert [(s.start, s.end, s.kind) for s in before] == [
        (0, 6, SpanKind.SUPPORTED),
        (6, 7, SpanKind.PLAIN),
        (7, 16, SpanKind.UNSUPPORTED),
    ]
    after = build_spans(cards, len(text), {1: cards[1].candidates[0]})
    assert [(s.start, s.end, s.kind) for s in after][2:] == [
        (7, 11, SpanKind.CONFIRMED),
        (11, 16, SpanKind.UNSUPPORTED),
    ]


def test_candidate_without_unsupported_part_is_still_shown_unsupported() -> None:
    reply = response("abc", [match(0, 3, "bm25"), match(0, 3, "semantic")], [])
    cards = build_cards(reply)
    assert len(cards) == 1 and len(cards[0].candidates) == 2
    assert build_spans(cards, 3, {})[0].kind is SpanKind.UNSUPPORTED


def test_word_the_api_forgot_is_shown_as_unsupported() -> None:
    text = "ốm, rất nặng!"
    cards = build_cards(response(text, [match(0, 2)], []))
    assert [(c.text, c.match is None) for c in cards] == [
        ("ốm", False),
        ("rất", True),
        ("nặng", True),
    ]


def test_utf16_offset_counts_emoji_twice() -> None:
    text = "a😀đi"
    assert [utf16_offset(text, i) for i in range(5)] == [0, 1, 3, 4, 5]


def test_response_for_other_text_or_out_of_range_is_rejected() -> None:
    with pytest.raises(LookupMismatch):
        check_response("a", response("b", [], []))
    with pytest.raises(LookupMismatch):
        check_response("ab", response("ab", [match(0, 3)], []))


def test_stream_url_and_bad_api_url() -> None:
    assert Settings(api_url="https://may/").stream_url == "wss://may/v1/stream"
    with pytest.raises(ValueError, match="không hợp lệ"):
        Settings(api_url="ftp://x")


def test_cwd_with_diacritics_is_replaced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "thư mục có dấu"
    source.mkdir()
    monkeypatch.chdir(source)
    monkeypatch.setattr("sys.executable", str(source / "Signora.exe"))
    monkeypatch.setenv("PROGRAMDATA", str(tmp_path / "data"))
    moved = ensure_ascii_cwd()
    assert Path(os.getcwd()) == moved
    assert str(moved).isascii()
