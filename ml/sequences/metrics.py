"""Metric phân đoạn và WER. Cộng số đếm trên cả tập rồi mới chia, kèm mẫu số."""

from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Self

from ml.sequences.compose import Word
from ml.sequences.manifest import TOLERANCE_MS

# Hai khoảng coi là khớp khi phần chung chiếm ít nhất chừng này của khoảng ngắn hơn.
OVERLAP_MIN = 0.2

Span = tuple[int, int]


def match_count(truth: Sequence[int], predicted: Sequence[int], tolerance_ms: int) -> int:
    """Số cặp ghép một-một nhiều nhất có lệch <= tolerance_ms."""
    left, right = sorted(truth), sorted(predicted)
    i = j = matched = 0
    while i < len(left) and j < len(right):
        if abs(left[i] - right[j]) <= tolerance_ms:
            matched, i, j = matched + 1, i + 1, j + 1
        elif left[i] < right[j]:
            i += 1
        else:
            j += 1
    return matched


def _overlaps(a: Span, b: Span) -> bool:
    common = min(a[1], b[1]) - max(a[0], b[0])
    return common > 0 and common >= OVERLAP_MIN * min(a[1] - a[0], b[1] - b[0])


class _Addable:
    def __add__(self, other: Self) -> Self:
        names = [field.name for field in fields(self)]  # type: ignore[arg-type]
        return type(self)(*(getattr(self, n) + getattr(other, n) for n in names))


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


@dataclass(frozen=True, slots=True)
class SegmentationCounts(_Addable):
    truth: int = 0
    predicted: int = 0
    boundary_matched: int = 0  # đầu và cuối đoạn đếm riêng, tối đa 2 mỗi đoạn
    false_emissions: int = 0  # đoạn đoán không trùng từ nào
    missed: int = 0  # từ không có đoạn nào
    over: int = 0  # số đoạn thừa do cắt một từ thành nhiều đoạn
    under: int = 0  # số ranh giới mất do gộp nhiều từ vào một đoạn
    duration_ms: int = 0

    def report(self) -> dict[str, float | int | None]:
        precision = _ratio(self.boundary_matched, 2 * self.predicted)
        recall = _ratio(self.boundary_matched, 2 * self.truth)
        f1 = _ratio(2 * self.boundary_matched, 2 * (self.truth + self.predicted))
        return {
            "boundary_precision": precision,
            "boundary_recall": recall,
            "boundary_f1": f1,
            "false_emissions_per_minute": _ratio(self.false_emissions * 60_000, self.duration_ms),
            **{field.name: getattr(self, field.name) for field in fields(self)},
        }


def segmentation_counts(
    words: Sequence[Word],
    predicted: Sequence[Span],
    duration_ms: int,
    tolerance_ms: int = TOLERANCE_MS,
) -> SegmentationCounts:
    truth = [(word.start_ms, word.end_ms) for word in words]
    per_word = [sum(_overlaps(t, p) for p in predicted) for t in truth]
    per_segment = [sum(_overlaps(t, p) for t in truth) for p in predicted]
    return SegmentationCounts(
        truth=len(truth),
        predicted=len(predicted),
        boundary_matched=sum(
            match_count([t[side] for t in truth], [p[side] for p in predicted], tolerance_ms)
            for side in (0, 1)
        ),
        false_emissions=per_segment.count(0),
        missed=per_word.count(0),
        over=sum(max(0, n - 1) for n in per_word),
        under=sum(max(0, n - 1) for n in per_segment),
        duration_ms=duration_ms,
    )


@dataclass(frozen=True, slots=True)
class WordErrors(_Addable):
    substitutions: int = 0
    insertions: int = 0
    deletions: int = 0
    reference: int = 0

    def report(self) -> dict[str, float | int | None]:
        errors = self.substitutions + self.insertions + self.deletions
        return {
            "wer": _ratio(errors, self.reference),
            **{field.name: getattr(self, field.name) for field in fields(self)},
        }


def word_errors(reference: Sequence[int], hypothesis: Sequence[int | None]) -> WordErrors:
    """None trong hypothesis là thẻ chưa chắc: vẫn chiếm một vị trí và không khớp nhãn nào."""
    # Mỗi ô: (tổng lỗi, S, I, D) của phép căn tốt nhất.
    row = [(j, 0, j, 0) for j in range(len(hypothesis) + 1)]
    for i, want in enumerate(reference, start=1):
        previous, row = row, [(i, 0, 0, i)]
        for j, got in enumerate(hypothesis, start=1):
            wrong = int(want != got)
            total, s, ins, d = previous[j - 1]
            options = [(total + wrong, s + wrong, ins, d)]
            total, s, ins, d = row[j - 1]
            options.append((total + 1, s, ins + 1, d))
            total, s, ins, d = previous[j]
            options.append((total + 1, s, ins, d + 1))
            row.append(min(options, key=lambda option: option[0]))
    _, s, ins, d = row[-1]
    return WordErrors(s, ins, d, len(reference))
