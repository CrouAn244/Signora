import unicodedata

import pytest

from signora.contracts.lookup import LookupResponse
from signora.retrieval.catalog import read_inventory
from signora.retrieval.service import (
    MAX_CANDIDATE_SPANS,
    REASON_NAME,
    REASON_NEGATION,
    REASON_NUMBER,
    REASON_SYMBOL,
    HybridLookup,
    SemanticUnavailable,
)
from tests.retrieval.helpers import FakeSemantic, ask, make_catalog


def solid(response: LookupResponse) -> list[tuple[str, str, str]]:
    return [
        (m.text, m.label_vi, m.match_type) for m in response.matches if not m.needs_confirmation
    ]


def candidates(response: LookupResponse) -> list[tuple[str, str]]:
    return [(m.text, m.label_vi) for m in response.matches if m.needs_confirmation]


def missing(response: LookupResponse) -> list[tuple[str, str]]:
    return [(p.text, p.reason) for p in response.unsupported_parts]


@pytest.mark.parametrize("text", ["tự tin", "Tự Tin", " TỰ  TIN! ", "tự_tin"])
def test_exact(text: str) -> None:
    response = ask(text)
    assert [(label, kind) for _, label, kind in solid(response)] == [("tự tin", "exact")]
    assert not response.unsupported_parts


def test_nfd_input_keeps_original_offsets() -> None:
    text = unicodedata.normalize("NFD", "em tự tin")
    [match] = [m for m in ask(text).matches if not m.needs_confirmation]
    assert text[match.start : match.end] == unicodedata.normalize("NFD", "tự tin")
    assert match.start == 3 and match.end == len(text)


def test_longest_match_wins_and_never_splits_words() -> None:
    assert solid(ask("học sinh ăn phở bò")) == [
        ("học sinh", "học sinh", "longest"),
        ("phở bò", "phở bò", "longest"),
    ]
    assert solid(ask("timer")) == []


def test_punctuation_separates_phrases() -> None:
    assert solid(ask("phở, bò")) == [("phở", "phở", "longest")]


def test_tone_style_labels_share_one_match() -> None:
    [match] = ask("tàu hoả").matches
    assert match.match_type == "exact"
    assert {v.label_vi for v in match.variants} == {"tàu hoả", "tàu hỏa"}
    assert solid(ask("thuỷ điện"))[0][2] == "exact"


@pytest.mark.parametrize(
    ("text", "label"), [("tu tin", "tự tin"), ("mỹ thuật", "môn mĩ thuật"), ("bác sỹ", "bác sĩ")]
)
def test_accentless_or_spelling_variants_need_confirmation(text: str, label: str) -> None:
    response = ask(text)
    assert not solid(response)
    assert (text, label) in candidates(response)
    assert "".join(t for t, _ in missing(response)) == text


def test_recognised_accentless_text_is_not_sent_to_the_model() -> None:
    catalog = make_catalog()
    semantic = FakeSemantic(catalog, {"tu tin": {"buồn": 0.99}})
    response = ask("tu tin", HybridLookup(catalog, semantic=semantic))
    assert candidates(response) == [("tu tin", "tự tin")] and not semantic.seen


def test_word_without_accents_is_searched_as_a_whole() -> None:
    service = HybridLookup(make_catalog(["trứng", "thứ", "tết_trung_thu", "sữa"]))
    assert ("trung thu", "tết trung thu") in candidates(ask("trung thu", service))


def test_accentless_phrase_is_not_cut_by_shorter_exact_label() -> None:
    response = ask("tim hieu")
    assert not solid(response) and candidates(response)[0] == ("tim hieu", "tìm hiểu")


def test_unaccented_word_in_accented_sentence_is_taken_literally() -> None:
    assert ("ba", "bà") not in candidates(ask("ba mệt mỏi"))


def test_negation_is_reported_and_never_dropped_by_candidates() -> None:
    catalog = make_catalog()
    semantic = FakeSemantic(
        catalog,
        {"vui": {"buồn": 0.99, "không muốn": 0.98}, "không vui": {"buồn": 0.99}},
    )
    response = ask("không vui", HybridLookup(catalog, semantic=semantic))
    assert ("không", REASON_NEGATION) in missing(response)
    # Ứng viên chỉ phủ "vui"; nhãn có phủ định bị loại vì đảo nghĩa.
    assert candidates(response) == [("vui", "buồn")]
    assert semantic.seen == ["vui"]
    assert solid(ask("không muốn")) == [("không muốn", "không muốn", "exact")]


@pytest.mark.parametrize(
    ("text", "part"),
    [("có 7 cái", "7"), ("ngày 8/3", "8/3"), ("giảm 5%", "5%"), ("âm -5 độ", "-5"), ("1.5", "1.5")],
)
def test_numbers_are_whole_and_unsupported(text: str, part: str) -> None:
    response = ask(text)
    assert (part, REASON_NUMBER) in missing(response)
    assert not any(ch.isdigit() for m in response.matches for ch in m.text)


@pytest.mark.parametrize("text", ["10.000", "10 000", "10,000", "10000"])
def test_grouped_numbers_match_the_label(text: str) -> None:
    assert solid(ask(text)) == [(text, "10 000", "exact")]


def test_dates_inside_labels() -> None:
    for text in ("ngày Quốc tế Phụ nữ 8/3", "Ngày quốc tế phụ nữ 08-03"):
        assert [m.label_vi for m in ask(text).matches] == ["ngày quốc tế phụ nữ 8 3"]


def test_names_and_symbols_are_reported() -> None:
    response = ask("Nguyễn Lan học ở Đà Lạt 😀")
    assert ("Nguyễn Lan", REASON_NAME) in missing(response)
    assert ("Đà Lạt", REASON_NAME) in missing(response)
    assert ("😀", REASON_SYMBOL) in missing(response)


def test_name_part_is_not_taken_as_a_common_word() -> None:
    catalog = make_catalog(["văn", "mẹ", "đi"])
    service = HybridLookup(catalog)
    response = ask("Nguyễn Văn An đi", service)
    assert missing(response) == [("Nguyễn Văn An", REASON_NAME)]
    # Đầu câu và văn bản viết hoa mọi tiếng vẫn tra bình thường.
    assert [m.label_vi for m in ask("Mẹ Lan đi", service).matches] == ["mẹ", "đi"]
    assert [m.label_vi for m in ask("Mẹ Đi", service).matches] == ["mẹ", "đi"]


def test_short_phrase_gets_candidates_even_when_one_word_is_known() -> None:
    catalog = make_catalog(["nhà", "bệnh_viện", "phở_bò"])
    semantic = FakeSemantic(catalog, {"nhà thương": {"bệnh viện": 0.95}})
    service = HybridLookup(catalog, semantic=semantic)
    response = ask("nhà thương", service)
    assert solid(response) == [("nhà", "nhà", "longest")]
    assert candidates(response) == [("nhà thương", "bệnh viện")]
    semantic.seen.clear()
    ask("phở bò ngon", service)
    ask("nhà thương ở xa quá", service)
    assert "phở bò ngon" not in semantic.seen, "đã khớp trọn một từ ghép"
    assert "nhà thương ở xa quá" not in semantic.seen, "chỉ áp dụng cho cụm ngắn"


def test_text_without_words_is_valid() -> None:
    response = ask(" ?! ")
    assert not response.matches and not response.unsupported_parts


def test_semantic_threshold_ranking_and_dedupe() -> None:
    catalog = make_catalog()
    table = {"kiệt sức": {"mệt mỏi": 0.95, "buồn": 0.93, "mẹ": 0.5}}
    service = HybridLookup(catalog, semantic=FakeSemantic(catalog, table), semantic_min_score=0.9)
    response = ask("kiệt sức", service)
    assert candidates(response) == [("kiệt sức", "mệt mỏi"), ("kiệt sức", "buồn")]
    assert all(m.match_type == "semantic" for m in response.matches)
    assert candidates(ask("kiệt sức", service, top_k=1)) == [("kiệt sức", "mệt mỏi")]
    assert missing(response)[0][0] == "kiệt sức"


def test_semantic_failure_degrades_then_recovers() -> None:
    catalog = make_catalog()
    semantic = FakeSemantic(catalog, {"kiệt sức": {"mệt mỏi": 0.95}})
    service = HybridLookup(catalog, semantic=semantic, semantic_detail="model-x")
    semantic.error = SemanticUnavailable("lỗi PostgreSQL")
    assert solid(ask("phở bò kiệt sức", service)) and not candidates(ask("kiệt sức", service))
    assert (service.semantic_status.available, service.semantic_status.detail) == (
        False,
        "lỗi PostgreSQL",
    )
    semantic.error = None
    assert candidates(ask("kiệt sức", service))
    assert service.semantic_status.available and service.semantic_status.detail == "model-x"


def test_candidate_spans_are_bounded_for_long_text() -> None:
    response = ask(("tu tin. " * 62).strip())
    spans = {(m.start, m.end) for m in response.matches}
    assert 0 < len(spans) <= MAX_CANDIDATE_SPANS
    assert len(response.unsupported_parts) == 62


def test_every_real_label_is_found_exactly() -> None:
    catalog = read_inventory(open("manifests/viesign/inventory.csv", "rb").read())  # noqa: SIM115
    service = HybridLookup(catalog)
    assert (len(catalog.labels), len(catalog.clips)) == (1182, 7664)
    for label in catalog.labels:
        for form in ("NFC", "NFD"):
            text = unicodedata.normalize(form, label.label_vi)  # type: ignore[arg-type]
            [match] = ask(text, service).matches
            assert match.match_type == "exact"
            assert label.label_vi in {match.label_vi, *(v.label_vi for v in match.variants)}
