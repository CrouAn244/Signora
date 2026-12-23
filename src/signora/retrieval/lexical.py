"""Khớp từ điển dài nhất và BM25 trên nhãn."""

from collections import defaultdict
from collections.abc import Callable, Sequence

from rank_bm25 import BM25Okapi

from signora.retrieval.text import Token, fold, spelling_variant, tokenize, unaccented


class Dictionary:
    """Khoá là dãy token của nhãn. Hai nhãn chỉ khác kiểu đặt dấu dùng chung một khoá."""

    def __init__(self, labels: Sequence[str]) -> None:
        self.keys = [tuple(t.text for t in tokenize(label)) for label in labels]
        if not all(self.keys):
            raise ValueError("có nhãn không chứa token nào")
        self._exact: dict[tuple[str, ...], list[int]] = defaultdict(list)
        self._loose: dict[tuple[str, ...], list[int]] = defaultdict(list)
        for index, key in enumerate(self.keys):
            self._exact[key].append(index)
            self._loose[tuple(map(fold, key))].append(index)
        self._longest = max(map(len, self.keys))

    def siblings(self, index: int) -> list[int]:
        return self._exact[self.keys[index]]

    def exact(self, tokens: Sequence[Token], start: int) -> tuple[int, list[int]]:
        """(số token, nhãn) của khớp dài nhất bắt đầu tại start; (0, []) khi không có."""
        return self._match(tokens, start, lambda words: self._exact.get(words, []))

    def loose(self, tokens: Sequence[Token], start: int) -> tuple[int, list[int]]:
        """Khớp khi thiếu dấu (hoc sinh) hoặc khác y/i (kỹ/kĩ). Không coi là khớp đúng."""

        def find(words: tuple[str, ...]) -> list[int]:
            found = self._loose.get(tuple(map(fold, words)), [])
            return [i for i in found if all(map(_compatible, words, self.keys[i]))]

        return self._match(tokens, start, find)

    def _match(
        self,
        tokens: Sequence[Token],
        start: int,
        find: Callable[[tuple[str, ...]], list[int]],
    ) -> tuple[int, list[int]]:
        if tokens[start].glued:
            return 0, []
        limit = start + 1
        while (
            limit < len(tokens) and limit - start < self._longest and not tokens[limit].after_break
        ):
            limit += 1
        for stop in range(limit, start, -1):
            if stop < len(tokens) and tokens[stop].glued:
                continue
            if found := find(tuple(t.text for t in tokens[start:stop])):
                return stop - start, found
        return 0, []


def _compatible(query: str, label: str) -> bool:
    return unaccented(query) or spelling_variant(query) == spelling_variant(label)


class Bm25Index:
    """Mỗi tiếng sinh hai term: đúng dấu và bỏ dấu (~). Điểm trả về là BM25 chia cho điểm của
    nhãn giả định trùng hẳn truy vấn, nên nằm trong [0, 1] và so được giữa các truy vấn."""

    def __init__(self, keys: Sequence[tuple[str, ...]]) -> None:
        self._bm25 = BM25Okapi([_terms(key) for key in keys])
        self._unknown = max(self._bm25.idf.values())

    def search(
        self, words: Sequence[str], limit: int, *, plain: bool = False
    ) -> list[tuple[int, float]]:
        """plain: văn bản gõ không dấu, chỉ tính term bỏ dấu cho tiếng không có trong từ vựng."""
        idf = self._bm25.idf
        terms = [term for term in _terms(words) if not plain or term.startswith("~") or term in idf]
        if not terms:
            return []
        model = self._bm25
        size = len(_terms(words)) / model.avgdl
        gain = (model.k1 + 1) / (1 + model.k1 * (1 - model.b + model.b * size))
        ideal = gain * sum(idf.get(term, self._unknown) for term in terms)
        scores = model.get_scores(terms) / ideal
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:limit]
        return [(i, min(float(scores[i]), 1.0)) for i in order if scores[i] > 0]


def _terms(words: Sequence[str]) -> list[str]:
    return [*words, *(f"~{fold(word)}" for word in words)]
