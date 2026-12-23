import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml.train.clips import ClipSet, build_clip_set
from ml.train.config import ExperimentConfig
from ml.train.synthetic import make_dataset
from tests.ml.conftest import tiny_config

torch = pytest.importorskip("torch")

from ml.train.network import NetworkFit, fit_network, logits_from_weights  # noqa: E402

CLASSES = 5
KINDS = ("gru", "tcn", "stgcn")


def clips(per_class: int, seed: int, config: ExperimentConfig) -> ClipSet:
    sequences, labels = make_dataset(CLASSES, per_class, seed)
    items = zip(sequences, labels.tolist(), strict=True)
    return build_clip_set(items, [config.features("gru")])[0]


def fit(kind: str, config: ExperimentConfig, checkpoint: Path, **changes: Any) -> NetworkFit:
    options: dict[str, Any] = {
        "features": config.features(kind),
        "network_config": config.networks[kind],
        "budget": config.budget,
        "augmentation": config.augment,
        "seed": 0,
        "device": "cpu",
        "checkpoint": checkpoint,
        "fingerprint": "f",
    } | changes
    val = options.pop("val", clips(3, 1, config))
    train = options.pop("train", clips(6, 0, config))
    return fit_network(kind, train, val, CLASSES, **options)


def state(weights: bytes) -> dict[str, Any]:
    result: dict[str, Any] = torch.load(io.BytesIO(weights), weights_only=True)
    return result


def same(a: bytes, b: bytes) -> bool:
    x, y = state(a), state(b)
    return x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)


@pytest.mark.parametrize("kind", KINDS)
def test_network_overfits_a_small_set(kind: str, tmp_path: Path) -> None:
    config = tiny_config(max_epochs=30, patience=30, learning_rate=0.02)
    train = clips(6, 0, config)
    result = fit(kind, config, tmp_path / "c.pt", train=train, val=train)
    assert result.best_macro_f1 is not None and result.best_macro_f1 > 0.95
    logits = logits_from_weights(
        result.weights, kind, train, CLASSES, config.features(kind), config.networks[kind]
    )
    assert (logits.argmax(1) == train.labels).mean() > 0.95
    assert result.history[-1]["train_loss"] < result.history[0]["train_loss"]


@pytest.mark.parametrize("kind", KINDS)
def test_resume_equals_uninterrupted_training(kind: str, tmp_path: Path) -> None:
    config = tiny_config()
    straight = fit(kind, config, tmp_path / "a.pt", val=None, stop_epoch=4)
    fit(kind, config, tmp_path / "b.pt", val=None, stop_epoch=2)
    resumed = fit(kind, config, tmp_path / "b.pt", val=None, stop_epoch=4)
    assert same(straight.weights, resumed.weights)
    assert [h["train_loss"] for h in straight.history] == [h["train_loss"] for h in resumed.history]
    assert resumed.best_epoch == 4


def test_seed_is_deterministic_and_changes_the_result(tmp_path: Path) -> None:
    config = tiny_config()
    a = fit("tcn", config, tmp_path / "a.pt")
    b = fit("tcn", config, tmp_path / "b.pt")
    c = fit("tcn", config, tmp_path / "c.pt", seed=1)
    assert same(a.weights, b.weights)
    assert not same(a.weights, c.weights)


def test_checkpoint_of_another_experiment_is_rejected(tmp_path: Path) -> None:
    config = tiny_config(max_epochs=1)
    fit("gru", config, tmp_path / "a.pt")
    with pytest.raises(ValueError, match="checkpoint"):
        fit("gru", config, tmp_path / "a.pt", fingerprint="other")


def test_early_stopping_returns_the_best_epoch_not_the_last(tmp_path: Path) -> None:
    config = tiny_config(max_epochs=40, patience=3, learning_rate=0.02)
    result = fit("gru", config, tmp_path / "a.pt")
    scores = [h["val_macro_f1"] for h in result.history]
    assert result.best_macro_f1 == max(scores)
    assert result.best_epoch == scores.index(max(scores)) + 1
    assert result.epochs == min(result.best_epoch + 3, 40)


def test_validation_labels_never_influence_the_weights_of_an_epoch(tmp_path: Path) -> None:
    config = tiny_config(max_epochs=1)
    val = clips(3, 1, config)
    shuffled = ClipSet(
        val.points, val.mask, val.dt_s, np.roll(val.labels, 4), val.valid, val.invalid_reasons
    )
    a = fit("tcn", config, tmp_path / "a.pt", val=val)
    b = fit("tcn", config, tmp_path / "b.pt", val=shuffled)
    assert same(a.weights, b.weights)


def test_missing_class_does_not_break_training(tmp_path: Path) -> None:
    config = tiny_config(max_epochs=1)
    full = clips(4, 0, config)
    keep = full.labels != 3
    train = ClipSet(
        full.points[keep], full.mask[keep], full.dt_s[keep], full.labels[keep], full.valid[keep], {}
    )
    result = fit("gru", config, tmp_path / "a.pt", train=train)
    assert np.isfinite(result.history[0]["train_loss"])


def test_refit_requires_a_fixed_epoch_count(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="stop_epoch"):
        fit("gru", tiny_config(), tmp_path / "a.pt", val=None)
