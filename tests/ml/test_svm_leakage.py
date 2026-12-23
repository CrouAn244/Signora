"""Scaler, PCA và gamma của SVM chỉ được học từ train (SN-011)."""

from dataclasses import fields

import numpy as np
import pytest

from ml.train.svm import SvmFit, SvmGrid, fit_svm

pytest.importorskip("sklearn")


def _fit(x_val: np.ndarray) -> SvmFit:
    rng = np.random.default_rng(0)
    y_train = np.arange(40) % 4
    x_train = rng.normal(0, 1, (40, 12)) + 3 * np.eye(4, 12)[y_train]
    y_val = np.arange(len(x_val)) % 4
    # Lưới một ô: val không còn gì để chọn, nên mọi khác biệt trong mô hình đều là rò rỉ.
    grid = SvmGrid(c=(3.0,), gamma_scale=(1.0,), pca_components=6)
    valid = np.ones(len(x_val), dtype=np.bool_)
    fit = fit_svm(x_train, y_train, x_val, y_val, valid, 4, grid, 0)
    np.testing.assert_allclose(fit.model.mean, x_train.mean(axis=0))
    np.testing.assert_allclose(fit.model.scale, x_train.std(axis=0))
    return fit


def test_changing_validation_never_changes_scaler_pca_or_support_vectors() -> None:
    rng = np.random.default_rng(1)
    near = _fit(rng.normal(0, 1, (16, 12)))
    far = _fit(rng.normal(500, 90, (60, 12)))
    for field in fields(near.model):
        left, right = getattr(near.model, field.name), getattr(far.model, field.name)
        np.testing.assert_array_equal(left, right, err_msg=field.name)
    assert near.trials != far.trials  # val thật sự được dùng để chấm
