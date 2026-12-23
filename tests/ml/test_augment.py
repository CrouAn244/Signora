from typing import Any

import numpy as np
import pytest

from ml.train.augment import augment
from ml.train.clips import ClipSet, build_clip_set
from ml.train.config import AugmentConfig, load_config
from ml.train.synthetic import make_dataset
from signora.features import FeatureConfig

OFF = AugmentConfig(
    rotate_deg=0,
    scale=0,
    shift=0,
    noise=0,
    time_crop=0,
    time_warp=0,
    hand_drop_probability=0,
    hand_drop_length=0,
)


def clips() -> ClipSet:
    sequences, labels = make_dataset(4, 5, seed=0)
    return build_clip_set(zip(sequences, labels.tolist(), strict=True), [FeatureConfig()])[0]


def run(config: AugmentConfig, seed: int = 0):  # type: ignore[no-untyped-def]
    c = clips()
    return augment(c.points, c.mask, c.dt_s, config, np.random.default_rng(seed))


def test_disabled_augmentation_is_identity() -> None:
    c = clips()
    points, mask, dt = run(OFF)
    assert np.allclose(points, c.points, atol=1e-5)
    assert np.array_equal(mask, c.mask)
    assert np.allclose(dt, c.dt_s)


def test_never_mirrors_and_never_swaps_hands() -> None:
    """Hướng quay của tam giác hai vai và hông giữ nguyên dấu ở mọi mẫu."""
    config = load_config().augment.model_copy(update={"noise": 0.0})

    def orientation(points: Any) -> Any:
        a, b = points[:, :, 12] - points[:, :, 11], points[:, :, 23] - points[:, :, 11]
        return np.sign(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0])

    before = orientation(clips().points)
    for seed in range(20):
        points, _, _ = run(config, seed)
        assert np.array_equal(orientation(points), before)
        assert (points[:, :, 11, 0] > points[:, :, 12, 0]).all()


def test_masked_points_stay_zero_and_hand_drop_only_removes_hands() -> None:
    config = OFF.model_copy(update={"hand_drop_probability": 1.0, "hand_drop_length": 1.0})
    c = clips()
    points, mask, _ = run(config)
    assert not (mask & ~c.mask).any()
    assert np.array_equal(mask[:, :, :25], c.mask[:, :, :25])
    assert (mask[:, :, 25:].sum() < c.mask[:, :, 25:].sum()) and (points[~mask] == 0).all()


def test_retiming_interpolates_only_between_visible_samples() -> None:
    c = clips()
    c.mask[:, 20:30, 50] = False
    c.points[~c.mask] = 0
    config = OFF.model_copy(update={"time_crop": 0.1, "time_warp": 0.5})
    points, mask, dt = augment(c.points, c.mask, c.dt_s, config, np.random.default_rng(1))
    assert (dt < c.dt_s).all()
    seen = np.where(c.mask[:, :, 50], c.points[:, :, 50, 1], np.nan)
    low, high = np.nanmin(seen, axis=1), np.nanmax(seen, axis=1)
    for i in range(len(points)):
        values = points[i, mask[i, :, 50], 50, 1]
        assert len(values)
        assert values.min() >= low[i] - 1e-5 and values.max() <= high[i] + 1e-5


def test_same_generator_state_gives_same_batch() -> None:
    config = load_config().augment
    a, b, other = run(config, 3), run(config, 3), run(config, 4)
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert not np.array_equal(a[0], other[0])


def test_config_rejects_unknown_augmentation() -> None:
    with pytest.raises(ValueError):
        AugmentConfig.model_validate({**OFF.model_dump(), "horizontal_flip": True})
