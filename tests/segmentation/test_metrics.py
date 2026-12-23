import pytest

from ml.sequences.compose import Word
from ml.sequences.metrics import (
    SegmentationCounts,
    WordErrors,
    match_count,
    segmentation_counts,
    word_errors,
)


def _words(*spans: tuple[int, int]) -> list[Word]:
    return [Word(start, end, 0) for start, end in spans]


def test_match_is_one_to_one_and_inclusive() -> None:
    assert match_count([1000], [700], 300) == 1
    assert match_count([1000], [699], 300) == 0
    assert match_count([1000], [900, 1000, 1100], 300) == 1
    # Ghép tham lam theo điểm gần nhất chỉ được 1 cặp ở đây; tối đa là 2.
    assert match_count([0, 300], [290, 600], 300) == 2


def test_perfect_segmentation() -> None:
    report = segmentation_counts(
        _words((0, 900), (2000, 3000)), [(0, 900), (2000, 3000)], 60_000
    ).report()
    assert report["boundary_f1"] == 1.0
    assert (report["false_emissions"], report["missed"]) == (0, 0)
    assert (report["over"], report["under"]) == (0, 0)


def test_over_and_under_segmentation() -> None:
    split = segmentation_counts(_words((0, 3000)), [(0, 1000), (1100, 2000), (2100, 3000)], 1)
    assert (split.over, split.under, split.missed) == (2, 0, 0)
    merged = segmentation_counts(_words((0, 1000), (2000, 3000)), [(0, 3000)], 1)
    assert (merged.over, merged.under, merged.missed) == (0, 1, 0)
    assert merged.boundary_matched == 2
    report = merged.report()
    assert report["boundary_precision"] == 1.0 and report["boundary_recall"] == 0.5


def test_false_emission_and_miss() -> None:
    counts = segmentation_counts(_words((0, 1000)), [(5000, 6000)], 30_000)
    assert (counts.false_emissions, counts.missed) == (1, 1)
    assert counts.report()["false_emissions_per_minute"] == 2.0
    grazing = segmentation_counts(_words((0, 1000)), [(950, 2000)], 1)
    assert grazing.false_emissions == 1


def test_empty_denominators_are_none() -> None:
    report = segmentation_counts([], [], 0).report()
    assert report["boundary_f1"] is None and report["boundary_precision"] is None
    assert word_errors([], [1]).report()["wer"] is None


def test_counts_are_pooled_not_averaged() -> None:
    total = SegmentationCounts(1, 1, 2) + SegmentationCounts(3, 3, 0)
    assert total.report()["boundary_f1"] == pytest.approx(2 / 8)
    errors = WordErrors(1, 0, 0, 1) + WordErrors(0, 0, 0, 9)
    assert errors.report()["wer"] == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected"),
    [
        ([1, 2, 3], [1, 2, 3], (0, 0, 0)),
        ([1, 2, 3], [1, 9, 3], (1, 0, 0)),
        ([1, 2, 3], [1, 3], (0, 0, 1)),
        ([1, 1], [1, 1, 1], (0, 1, 0)),
        ([1, 2], [], (0, 0, 2)),
        ([1, 2], [None, 2], (1, 0, 0)),
        ([1, 2, 3, 4], [2, 3, 4, 5], (0, 1, 1)),
    ],
)
def test_word_errors(
    reference: list[int], hypothesis: list[int | None], expected: tuple[int, int, int]
) -> None:
    result = word_errors(reference, hypothesis)
    assert (result.substitutions, result.insertions, result.deletions) == expected
    assert result.reference == len(reference)
