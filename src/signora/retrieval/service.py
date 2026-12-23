"""Bản cài LookupService: khớp từ điển, phần còn lại lấy ứng viên BM25 và ngữ nghĩa."""

import logging
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Protocol

from signora.contracts.lookup import (
    Entry,
    IllustrationSet,
    LookupRequest,
    LookupResponse,
    Match,
    MatchType,
    UnsupportedPart,
)
from signora.retrieval.catalog import (
    ATTRIBUTION,
    RIGHTS_STATUS,
    Catalog,
    CatalogLabel,
    Clip,
    select_clips,
)
from signora.retrieval.lexical import Bm25Index, Dictionary
from signora.retrieval.text import Token, tokenize, unaccented

logger = logging.getLogger("signora.retrieval")

# Chọn trên tập dev của ml/retrieval_eval, xem docs/retrieval/danh-gia-tra-cuu.md.
BM25_MIN_SCORE = 0.6
SEMANTIC_MIN_SCORE = 0.88
# Văn bản tối đa 500 ký tự; quá số đoạn này thì đoạn sau chỉ báo chưa hỗ trợ, không có gợi ý.
MAX_CANDIDATE_SPANS = 16
MAX_PHRASE_TOKENS = 4

NEGATIONS = frozenset({"không", "chưa", "chẳng", "chả", "đừng", "chớ", "khong"})
# fmt: off
NUMBER_WORDS = frozenset({
    "một", "hai", "ba", "bốn", "tư", "năm", "sáu", "bảy", "bẩy", "tám", "chín", "mười", "mươi",
    "trăm", "nghìn", "ngàn", "vạn", "triệu", "tỷ", "tỉ",
})
TIME_WORDS = frozenset({
    "giờ", "phút", "giây", "ngày", "tháng", "năm", "tuần", "hôm", "nay", "mai", "sáng", "trưa",
    "chiều", "tối", "đêm",
})
# fmt: on

REASON_SYMBOL = "ký hiệu hoặc biểu tượng, chưa có trong từ điển"
REASON_NUMBER = "số chưa có trong từ điển"
REASON_NEGATION = "từ phủ định chưa có trong từ điển"
REASON_NAME = "có thể là tên riêng, chưa có trong từ điển"
REASON_TIME = "từ chỉ thời gian chưa có trong từ điển"
REASON_OTHER = "chưa có trong từ điển"


class SemanticUnavailable(Exception):
    """Thông báo không chứa văn bản tra cứu hay chuỗi kết nối."""


class SemanticIndex(Protocol):
    def search(self, texts: Sequence[str], limit: int) -> list[list[tuple[int, float]]]:
        """Mỗi văn bản: (label_id, cosine) giảm dần. Hỏng thì ném SemanticUnavailable."""
        ...


@dataclass(frozen=True, slots=True)
class SemanticStatus:
    available: bool
    detail: str  # mã model khi chạy được, lý do khi không


class MediaResolver(Protocol):
    def video_url(self, clip: Clip) -> str | None: ...

    def illustrations(self, clip: Clip) -> IllustrationSet | None: ...


class NoMedia:
    def video_url(self, clip: Clip) -> str | None:
        return None

    def illustrations(self, clip: Clip) -> IllustrationSet | None:
        return None


@dataclass(frozen=True, slots=True)
class _Hit:
    first: int
    last: int  # chỉ số token cuối, tính cả
    label_id: int
    kind: MatchType
    score: float


class HybridLookup:
    def __init__(
        self,
        catalog: Catalog,
        *,
        semantic: SemanticIndex | None = None,
        semantic_detail: str = "chưa cấu hình model embedding",
        media: MediaResolver | None = None,
        bm25_min_score: float = BM25_MIN_SCORE,
        semantic_min_score: float = SEMANTIC_MIN_SCORE,
    ) -> None:
        self.catalog = catalog
        self._dictionary = Dictionary([label.label_vi for label in catalog.labels])
        self._bm25 = Bm25Index(self._dictionary.keys)
        self._negated = [not NEGATIONS.isdisjoint(key) for key in self._dictionary.keys]
        self._semantic = semantic
        self._status = SemanticStatus(semantic is not None, semantic_detail)
        self._detail = semantic_detail
        self._media = media or NoMedia()
        self._bm25_min = bm25_min_score
        self._semantic_min = semantic_min_score

    @property
    def semantic_status(self) -> SemanticStatus:
        """Trạng thái theo lần tra cứu gần nhất; lỗi tạm thời tự hết khi lượt sau chạy được."""
        return self._status

    def lookup(self, request: LookupRequest) -> LookupResponse:
        text = request.text
        tokens = tokenize(text)
        hits, missing = self._dictionary_pass(tokens)
        reasons = _reasons(tokens)
        runs = _runs(tokens, missing, lambda _: True)
        candidates = self._candidates(tokens, hits, runs, request.top_k)
        ordered = sorted([*hits, *candidates], key=lambda hit: hit.first)
        matches = [self._to_match(text, tokens, hit) for hit in ordered]
        parts = []
        for run in _runs(tokens, missing, lambda i: reasons[i] == reasons[i - 1]):
            start, end = tokens[run[0]].start, tokens[run[-1]].end
            parts.append(
                UnsupportedPart(start=start, end=end, text=text[start:end], reason=reasons[run[0]])
            )
        return LookupResponse(
            text=text,
            matches=matches,
            unsupported_parts=parts,
            catalog_version=self.catalog.version,
        )

    def _dictionary_pass(self, tokens: Sequence[Token]) -> tuple[list[_Hit], list[int]]:
        plain = all(unaccented(t.text) for t in tokens)
        names = _inside_names(tokens)
        hits: list[_Hit] = []
        missing: list[int] = []
        index = 0
        while index < len(tokens):
            size, labels = self._dictionary.exact(tokens, index)
            if plain:
                # Câu gõ không dấu: "tim hieu" không được cắt thành "tim" + phần thừa.
                loose, _ = self._dictionary.loose(tokens, index)
                if loose > size:
                    missing += range(index, index + loose)
                    index += loose
                    continue
            if size == 1 and names[index]:
                size = 0  # "Văn" trong "Nguyễn Văn An" không phải môn văn
            if size:
                kind: MatchType = "exact" if size == len(tokens) else "longest"
                hits.append(_Hit(index, index + size - 1, labels[0], kind, 1.0))
            else:
                missing.append(index)
            index += size or 1
        return hits, missing

    def _candidates(
        self,
        tokens: Sequence[Token],
        direct: list[_Hit],
        runs: list[list[int]],
        top_k: int,
    ) -> list[_Hit]:
        plain = all(unaccented(t.text) for t in tokens)
        hits: list[_Hit] = []
        segments = _short_phrases(tokens, direct)
        for run in runs:
            loose = self._loose_pass(tokens, run, plain, top_k)
            hits += loose
            # Cả đoạn đã nhận ra là một nhãn gõ thiếu dấu thì không đoán thêm. Chỉ nhận ra từng
            # tiếng ("trung", "thu") thì vẫn tìm cả đoạn, vì có thể là từ vốn không có dấu.
            known = {(hit.first, hit.last) for hit in loose}
            segments += [s for s in _segments(tokens, run) if (s[0], s[-1]) not in known]
        segments = segments[:MAX_CANDIDATE_SPANS]
        semantic = self._search_semantic(tokens, segments, top_k)
        for segment, found in zip(segments, semantic, strict=True):
            words = [tokens[i].text for i in segment]
            lexical = [
                (label_id, score)
                for label_id, score in self._bm25.search(words, top_k + 10, plain=plain)
                if score >= self._bm25_min
            ]
            first, last = segment[0], segment[-1]
            hits += [_Hit(first, last, i, "bm25", s) for i, s in lexical]
            hits += [_Hit(first, last, i, "semantic", s) for i, s in found]
        return self._limit(tokens, direct, hits, top_k)

    def _loose_pass(
        self, tokens: Sequence[Token], run: list[int], plain: bool, top_k: int
    ) -> list[_Hit]:
        hits: list[_Hit] = []
        window = [tokens[i] for i in run]
        index = 0
        while index < len(window):
            size, labels = self._dictionary.loose(window, index)
            words = [t.text for t in window[index : index + size]]
            # Câu có dấu thì tiếng không dấu là chủ ý ("ba" khác "bà"), chỉ nhận khác biệt y/i.
            if size and (plain or not any(map(unaccented, words))):
                scores = dict(self._bm25.search(words, len(self.catalog.labels), plain=plain))
                ranked = sorted(labels, key=lambda i: (-scores.get(i, 0.0), i))[:top_k]
                hits += [
                    _Hit(run[index], run[index + size - 1], i, "bm25", scores.get(i, 0.0))
                    for i in ranked
                ]
            index += size or 1
        return hits

    def _search_semantic(
        self, tokens: Sequence[Token], segments: list[list[int]], top_k: int
    ) -> list[list[tuple[int, float]]]:
        if self._semantic is None or not segments:
            return [[] for _ in segments]
        texts = [" ".join(tokens[i].text for i in segment) for segment in segments]
        try:
            found = self._semantic.search(texts, top_k + 10)
        except SemanticUnavailable as error:
            if self._status.available:
                logger.warning("semantic_unavailable: %s", error)
            self._status = SemanticStatus(False, str(error))
            return [[] for _ in segments]
        self._status = SemanticStatus(True, self._detail)
        return [[(i, s) for i, s in row if s >= self._semantic_min] for row in found]

    def _limit(
        self, tokens: Sequence[Token], direct: list[_Hit], hits: list[_Hit], top_k: int
    ) -> list[_Hit]:
        """Mỗi vị trí tối đa top_k nhãn, chỗ chồng nhau không lặp nhãn, không đánh rơi phủ định."""
        kept: list[_Hit] = []
        count: Counter[tuple[int, int]] = Counter()
        for hit in hits:
            span = (hit.first, hit.last)
            if count[span] == top_k or (span not in count and len(count) == MAX_CANDIDATE_SPANS):
                continue
            negated = any(tokens[i].text in NEGATIONS for i in range(hit.first, hit.last + 1))
            group = self._dictionary.siblings(hit.label_id)
            repeated = any(
                other.label_id in group and other.first <= hit.last and hit.first <= other.last
                for other in [*direct, *kept]
            )
            if repeated or negated != self._negated[hit.label_id]:
                continue
            count[span] += 1
            kept.append(hit)
        return kept

    def _to_match(self, text: str, tokens: Sequence[Token], hit: _Hit) -> Match:
        start, end = tokens[hit.first].start, tokens[hit.last].end
        labels = [self.catalog.labels[i] for i in self._dictionary.siblings(hit.label_id)]
        return Match(
            start=start,
            end=end,
            text=text[start:end],
            label_vi=labels[0].label_vi,
            match_type=hit.kind,
            score=hit.score,
            needs_confirmation=hit.kind in ("bm25", "semantic"),
            variants=self._variants(labels),
        )

    def _variants(self, labels: Iterable[CatalogLabel]) -> list[Entry]:
        names = {clip.entry_id: label.label_vi for label in labels for clip in label.clips}
        clips = [clip for label in labels for clip in label.clips]
        pictures = {c.entry_id: s for c in clips if (s := self._media.illustrations(c))}
        urls = {c.entry_id: self._media.video_url(c) for c in clips}
        chosen = select_clips(
            clips,
            available=lambda c: urls[c.entry_id] is not None,
            preferred=lambda c: c.entry_id in pictures,
        )
        return [
            Entry(
                entry_id=clip.entry_id,
                label_vi=names[clip.entry_id],
                video_url=urls[clip.entry_id],
                attribution=ATTRIBUTION,
                rights_status=RIGHTS_STATUS,
                illustrations=pictures.get(clip.entry_id),
            )
            for clip in chosen
        ]


def _runs(
    tokens: Sequence[Token], indexes: Sequence[int], joins: Callable[[int], bool]
) -> list[list[int]]:
    """Gom chỉ số liên tiếp, không vắt qua dấu câu; cụm số dính nhau luôn ở cùng nhóm."""
    runs: list[list[int]] = [[indexes[0]]] if indexes else []
    for previous, index in pairwise(indexes):
        together = index == previous + 1 and (
            tokens[index].glued or (not tokens[index].after_break and joins(index))
        )
        if together:
            runs[-1].append(index)
        else:
            runs.append([index])
    return runs


def _short_phrases(tokens: Sequence[Token], direct: list[_Hit]) -> list[list[int]]:
    """Cụm ngắn mà từ điển chỉ bắt được tiếng lẻ ("nhà" trong "nhà thương"): tìm thêm cả cụm."""
    alone = {hit.first for hit in direct if hit.first == hit.last}
    covered = {i for hit in direct for i in range(hit.first, hit.last + 1)}
    return [
        phrase
        for phrase in _runs(tokens, range(len(tokens)), lambda _: True)
        if 2 <= len(phrase) <= MAX_PHRASE_TOKENS
        and not alone.isdisjoint(phrase)
        and covered.intersection(phrase) <= alone
        and not covered.issuperset(phrase)
        and all(tokens[i].kind == "word" for i in phrase)
    ]


def _segments(tokens: Sequence[Token], run: list[int]) -> list[list[int]]:
    """Phần đem tìm gần đúng: bỏ phủ định, số và ký hiệu vì gợi ý cho chúng dễ sai nghĩa."""
    segments: list[list[int]] = [[]]
    for index in run:
        token = tokens[index]
        if token.kind != "word" or token.text in NEGATIONS:
            segments.append([])
        else:
            segments[-1].append(index)
    return [segment for segment in segments if segment]


def _names(tokens: Sequence[Token]) -> list[bool]:
    """Viết hoa giữa câu, hoặc đầu câu mà tiếng sau cũng viết hoa. Văn bản viết hoa mọi tiếng thì
    chữ hoa không nói lên điều gì."""
    if all(t.capitalized for t in tokens):
        return [False] * len(tokens)
    result = []
    for index, token in enumerate(tokens):
        following = tokens[index + 1] if index + 1 < len(tokens) else None
        opening = index == 0 or token.after_break
        next_upper = following is not None and following.capitalized and not following.after_break
        result.append(token.capitalized and (not opening or next_upper))
    return result


def _inside_names(tokens: Sequence[Token]) -> list[bool]:
    """Tiếng viết hoa đứng sau một tiếng viết hoa khác trong cùng tên."""
    names = _names(tokens)
    return [
        name and index > 0 and names[index - 1] and not tokens[index].after_break
        for index, name in enumerate(names)
    ]


def _reasons(tokens: Sequence[Token]) -> list[str]:
    names = _names(tokens)
    reasons: list[str] = []
    for index, token in enumerate(tokens):
        following = tokens[index + 1] if index + 1 < len(tokens) else None
        glued_number = (token.glued and tokens[index - 1].kind == "number") or (
            following is not None and following.glued and following.kind == "number"
        )
        if token.kind == "number" or glued_number:
            reasons.append(REASON_NUMBER)
        elif token.kind == "symbol":
            reasons.append(REASON_SYMBOL)
        elif token.text in NEGATIONS:
            reasons.append(REASON_NEGATION)
        elif names[index]:
            reasons.append(REASON_NAME)
        elif token.text in TIME_WORDS:
            reasons.append(REASON_TIME)
        elif token.text in NUMBER_WORDS:
            reasons.append(REASON_NUMBER)
        else:
            reasons.append(REASON_OTHER)
    return reasons
