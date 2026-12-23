"""Độ đo closed-set và từ chối. Clip không dùng được (dự đoán -1) vẫn nằm trong mẫu số."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]
INVALID = -1  # không có dự đoán: clip bị pipeline từ chối


def confusion_matrix(truth: IntArray, predicted: IntArray, classes: int) -> IntArray:
    """[C, C + 1]; cột cuối là clip không có dự đoán."""
    matrix = np.zeros((classes, classes + 1), dtype=np.int64)
    np.add.at(matrix, (truth, np.where(predicted == INVALID, classes, predicted)), 1)
    return matrix


@dataclass(frozen=True, slots=True)
class ClassificationReport:
    clips: int
    invalid: int
    scored_classes: int  # số lớp có mẫu, mẫu số của macro-F1
    top1: float
    macro_f1: float
    precision: FloatArray  # [C]; NaN ở lớp không có mẫu
    recall: FloatArray
    f1: FloatArray
    support: IntArray
    confusion: IntArray

    def summary(self) -> dict[str, Any]:
        return {
            "clips": self.clips,
            "invalid": self.invalid,
            "scored_classes": self.scored_classes,
            "top1": self.top1,
            "macro_f1": self.macro_f1,
        }


def classification_report(
    truth: IntArray, predicted: IntArray, classes: int
) -> ClassificationReport:
    """macro-F1 chỉ lấy trung bình trên lớp có mẫu; lớp không có mẫu không được gán điểm 0."""
    if len(truth) == 0:
        raise ValueError("không có mẫu để chấm")
    matrix = confusion_matrix(truth, predicted, classes)
    hit = np.diag(matrix[:, :classes]).astype(np.float64)
    support = matrix.sum(axis=1)
    chosen = matrix[:, :classes].sum(axis=0)
    has = support > 0
    precision = np.where(has, hit / np.maximum(chosen, 1), np.nan)
    recall = np.where(has, hit / np.maximum(support, 1), np.nan)
    f1 = np.where(has, 2 * hit / np.maximum(support + chosen, 1), np.nan)
    return ClassificationReport(
        clips=len(truth),
        invalid=int((predicted == INVALID).sum()),
        scored_classes=int(has.sum()),
        top1=float(hit.sum() / len(truth)),
        macro_f1=float(f1[has].mean()),
        precision=precision,
        recall=recall,
        f1=f1,
        support=support,
        confusion=matrix,
    )


def auroc(known: FloatArray, unknown: FloatArray) -> float:
    """P(điểm known > điểm unknown), hoà tính nửa. Điểm cao nghĩa là thuộc vocab."""
    if len(known) == 0 or len(unknown) == 0:
        raise ValueError("AUROC cần cả mẫu known và unknown")
    ordered = np.sort(unknown)
    below = np.searchsorted(ordered, known, side="left")
    not_above = np.searchsorted(ordered, known, side="right")
    return float((below + not_above).sum() / 2 / (len(known) * len(unknown)))


@dataclass(frozen=True, slots=True)
class RejectionReport:
    threshold: float
    auroc: float
    far: float  # unknown được nhận / unknown
    coverage: float  # known được nhận / known
    accepted_accuracy: float | None  # đúng nhãn / known được nhận; None khi không nhận clip nào
    known_clips: int
    unknown_clips: int
    accepted_known: int


def rejection_report(
    known_scores: FloatArray,
    correct: NDArray[np.bool_],
    unknown_scores: FloatArray,
    threshold: float,
) -> RejectionReport:
    """Clip không dùng được có điểm -inf: luôn bị từ chối, vẫn nằm trong mẫu số."""
    accepted = known_scores >= threshold
    count = int(accepted.sum())
    return RejectionReport(
        threshold=threshold,
        auroc=auroc(known_scores, unknown_scores),
        far=float((unknown_scores >= threshold).mean()),
        coverage=float(accepted.mean()),
        accepted_accuracy=float(correct[accepted].mean()) if count else None,
        known_clips=len(known_scores),
        unknown_clips=len(unknown_scores),
        accepted_known=count,
    )


def choose_threshold(
    known_scores: FloatArray, correct: NDArray[np.bool_], unknown_scores: FloatArray
) -> float:
    """Ngưỡng cực đại P(nhận và đúng | known) - P(nhận | unknown); hoà thì lấy ngưỡng cao hơn."""
    if len(known_scores) == 0 or len(unknown_scores) == 0:
        raise ValueError("chọn ngưỡng cần cả mẫu known và unknown")
    pooled = np.concatenate([known_scores, unknown_scores])
    candidates = np.unique(pooled[np.isfinite(pooled)])
    if len(candidates) == 0:
        raise ValueError("không có điểm hữu hạn để chọn ngưỡng")
    good = np.sort(known_scores[correct])
    bad = np.sort(unknown_scores)
    gain = (len(good) - np.searchsorted(good, candidates)) / len(known_scores)
    cost = (len(bad) - np.searchsorted(bad, candidates)) / len(bad)
    utility = gain - cost
    return float(candidates[np.flatnonzero(utility == utility.max())[-1]])
