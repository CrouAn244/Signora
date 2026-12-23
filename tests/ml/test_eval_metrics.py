import numpy as np
import pytest

from ml.eval.metrics import (
    INVALID,
    auroc,
    choose_threshold,
    classification_report,
    rejection_report,
)


def test_report_matches_scikit_learn_when_every_class_has_support() -> None:
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    truth = np.concatenate([np.arange(7), rng.integers(0, 7, 80)])
    predicted = np.where(rng.random(87) < 0.5, truth, rng.integers(0, 7, 87))
    report = classification_report(truth, predicted, 7)
    p, r, f, s = metrics.precision_recall_fscore_support(truth, predicted, zero_division=0)
    assert np.allclose(report.precision, p)
    assert np.allclose(report.recall, r)
    assert np.allclose(report.f1, f)
    assert np.array_equal(report.support, s)
    assert report.macro_f1 == pytest.approx(f.mean())
    assert report.top1 == pytest.approx((truth == predicted).mean())


def test_invalid_clips_stay_in_the_denominator() -> None:
    truth = np.array([0, 0, 1, 1])
    report = classification_report(truth, np.array([0, INVALID, 1, INVALID]), 2)
    assert (report.clips, report.invalid, report.top1) == (4, 2, 0.5)
    assert report.recall.tolist() == [0.5, 0.5]
    assert report.precision.tolist() == [1, 1]
    assert report.confusion[:, 2].tolist() == [1, 1]


def test_class_without_samples_gets_no_score_but_wrong_guesses_still_count() -> None:
    report = classification_report(np.array([0, 0, 1]), np.array([0, 2, 1]), 3)
    assert report.scored_classes == 2
    assert np.isnan(report.f1[2]) and np.isnan(report.recall[2])
    assert report.macro_f1 == pytest.approx((2 / 3 + 1) / 2)


def test_auroc_convention_and_ties() -> None:
    assert auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1
    assert auroc(np.array([0.0]), np.array([1.0])) == 0
    assert auroc(np.array([1.0]), np.array([1.0])) == 0.5
    assert auroc(np.array([-np.inf, 2.0]), np.array([1.0])) == 0.5


def test_threshold_maximizes_correct_acceptance_minus_false_acceptance() -> None:
    known = np.array([0.9, 0.8, 0.7, 0.2])
    correct = np.array([True, True, False, True])
    unknown = np.array([0.75, 0.1, 0.05, -np.inf])
    threshold = choose_threshold(known, correct, unknown)
    # 0.8: 2/4 - 0/4 = 0,5; 0.2: 3/4 - 1/4 = 0,5 -> hoà, lấy ngưỡng cao
    assert threshold == 0.8
    report = rejection_report(known, correct, unknown, threshold)
    assert (report.far, report.coverage, report.accepted_accuracy) == (0, 0.5, 1)
    lower = rejection_report(known, correct, unknown, 0.7)
    assert (lower.far, lower.coverage) == (0.25, 0.75)
    assert lower.accepted_accuracy == pytest.approx(2 / 3)


def test_nothing_accepted_has_no_accuracy() -> None:
    report = rejection_report(np.array([0.1]), np.array([True]), np.array([0.2]), 0.5)
    assert report.accepted_accuracy is None
    assert report.coverage == 0


def test_empty_pools_are_errors() -> None:
    empty = np.array([])
    with pytest.raises(ValueError):
        choose_threshold(np.array([1.0]), np.array([True]), empty)
    with pytest.raises(ValueError):
        classification_report(empty.astype(int), empty.astype(int), 2)
