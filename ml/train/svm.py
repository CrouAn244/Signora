"""SVM RBF baseline: scaler và PCA chỉ fit trên train, C/gamma chọn theo macro-F1 validation."""

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ml.eval.metrics import INVALID, classification_report
from signora.bundle.svm import SvmModel

IntArray = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class SvmGrid:
    """gamma nhân với 1/(số chiều * phương sai), tức gamma='scale' của scikit-learn."""

    c: Sequence[float] = (1.0, 3.0, 10.0, 30.0, 100.0)
    gamma_scale: Sequence[float] = (0.1, 0.3, 1.0, 3.0)
    pca_components: int = 128


@dataclass(frozen=True, slots=True)
class SvmFit:
    model: SvmModel
    chosen: dict[str, float]
    trials: list[dict[str, float]]
    seconds: float


def with_invalid(predicted: IntArray, valid: NDArray[np.bool_]) -> IntArray:
    """Trải dự đoán của clip hợp lệ ra toàn bộ tập; clip không hợp lệ nhận INVALID."""
    full = np.full(len(valid), INVALID, dtype=np.int64)
    full[valid] = predicted
    return full


def fit_svm(
    x_train: NDArray[Any],
    y_train: IntArray,
    x_val: NDArray[Any],
    y_val: IntArray,
    val_valid: NDArray[np.bool_],
    num_labels: int,
    grid: SvmGrid,
    seed: int,
) -> SvmFit:
    """x_val chỉ gồm clip hợp lệ; y_val và val_valid phủ toàn bộ tập val."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    started = time.perf_counter()
    scaler = StandardScaler().fit(x_train)
    scaled = scaler.transform(x_train)
    components = min(grid.pca_components, *(n - 1 for n in x_train.shape))
    pca = PCA(components, svd_solver="full", random_state=seed).fit(scaled)
    reduced = pca.transform(scaled)
    base_gamma = 1 / (reduced.shape[1] * reduced.var())

    best: tuple[float, SvmModel, dict[str, float]] | None = None
    trials: list[dict[str, float]] = []
    for c in grid.c:
        for gamma_scale in grid.gamma_scale:
            svc = SVC(
                C=c, gamma=float(gamma_scale * base_gamma), class_weight="balanced", cache_size=500
            ).fit(reduced, y_train)
            model = SvmModel.from_sklearn(scaler, pca, svc, num_labels)
            predicted = model.logits(x_val).argmax(axis=1).astype(np.int64)
            report = classification_report(y_val, with_invalid(predicted, val_valid), num_labels)
            trial = {
                "C": c,
                "gamma_scale": gamma_scale,
                "val_macro_f1": report.macro_f1,
                "val_top1": report.top1,
            }
            trials.append(trial)
            # hoà thì giữ cấu hình đứng trước trong lưới (C nhỏ hơn)
            if best is None or report.macro_f1 > best[0]:
                best = (report.macro_f1, model, trial)
    assert best is not None
    chosen = {
        "C": best[2]["C"],
        "gamma_scale": best[2]["gamma_scale"],
        "gamma": float(best[1].gamma),
        "pca_components": components,
    }
    return SvmFit(best[1], chosen, trials, time.perf_counter() - started)
