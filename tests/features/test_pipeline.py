from dataclasses import replace

import numpy as np
import pytest

from ml.train.synthetic import make_sequence
from signora.contracts.codec import LEFT_HAND_SLICE, NUM_POSE, RIGHT_HAND_SLICE
from signora.contracts.sequence import KeypointArrays
from signora.features import (
    FeatureConfig,
    InvalidSequence,
    channel_count,
    network_channels,
    prepare,
    svm_features,
)
from signora.features.graph import LOCAL_REFERENCE, PARENT, adjacency

CONFIG = FeatureConfig()


def sequence(label: int = 0, seed: int = 0) -> KeypointArrays:
    return make_sequence(label, np.random.default_rng(seed))


def edited(base: KeypointArrays, **changes: object) -> KeypointArrays:
    return replace(base, **changes)  # type: ignore[arg-type]


def hide(base: KeypointArrays, frames: object, points: object) -> KeypointArrays:
    mask = base.mask.copy()
    mask[frames, points] = False  # type: ignore[index]
    # Giá trị ở điểm bị che là rác: kết quả không được phụ thuộc vào nó.
    values = np.where(mask[..., None], base.points, 0.777).astype(np.float32)
    return edited(base, points=values, mask=mask)


def moving_line(t_ms: list[int], width: int = 200, height: int = 100) -> KeypointArrays:
    """Vai cố định (rộng 20 px ngang), mọi điểm tay phải đi ngang đều 0,1 px/ms."""
    t = np.array(t_ms, dtype=np.int64)
    pixels = np.zeros((len(t), 67, 3))
    pixels[:, :, :2] = [100, 50]
    pixels[:, 11, 0], pixels[:, 12, 0] = 110, 90
    pixels[:, RIGHT_HAND_SLICE, 0] = 100 + 0.1 * (t - t[0])[:, None]
    points = (pixels / [width, height, width]).astype(np.float32)
    return KeypointArrays(points, np.ones((len(t), 67), np.bool_), t, width, height)


def test_normalize_uses_pixels_and_shoulder_units() -> None:
    result = prepare(moving_line(list(range(0, 1001, 40))), CONFIG)
    assert result.points[0, 11, :2] == pytest.approx([0.5, 0], abs=1e-5)
    assert result.points[0, 12, :2] == pytest.approx([-0.5, 0], abs=1e-5)
    # 100 px / 20 px bề rộng vai
    assert result.points[-1, 50, 0] == pytest.approx(5, abs=1e-4)
    assert result.dt_s * (CONFIG.frames - 1) == pytest.approx(1.0)


def test_result_is_independent_of_position_size_and_aspect_ratio() -> None:
    base = sequence()
    pixels = base.points[..., :2] * [base.width, base.height]
    moved = np.zeros_like(base.points)
    moved[..., :2] = (pixels * 1.7 + [35, 60]) / [1920, 1080]
    other = edited(base, points=moved, width=1920, height=1080)
    a, b = prepare(base, CONFIG), prepare(other, CONFIG)
    assert np.array_equal(a.mask, b.mask)
    assert np.allclose(a.points, b.points, atol=1e-3)


def test_resampling_follows_timestamps_not_frame_index() -> None:
    uneven = [0, 10, 20, 30, 300, 310, 600, 990, 1000]
    result = prepare(moving_line(uneven), CONFIG)
    assert result.mask.all()
    expected = np.linspace(0, 5, CONFIG.frames)
    assert np.allclose(result.points[:, 50, 0], expected, atol=1e-3)


def test_long_gap_is_masked_and_short_gap_is_interpolated() -> None:
    times = [*range(0, 401, 40), *range(1000, 1401, 40)]
    result = prepare(moving_line(times), CONFIG)
    at = np.linspace(0, 1400, CONFIG.frames)
    inside = (at > 400) & (at < 1000)
    assert not result.mask[inside].any()
    assert result.mask[~inside].all()
    assert (result.points[inside] == 0).all()
    relaxed = prepare(moving_line(times), replace(CONFIG, max_gap_ms=600))
    assert relaxed.mask.all()


def test_gap_of_one_point_does_not_affect_others_or_use_placeholder_values() -> None:
    base = moving_line(list(range(0, 2001, 40)))
    result = prepare(hide(base, slice(15, 35), 50), CONFIG)
    at = np.linspace(0, 2000, CONFIG.frames)
    lost = (at > 14 * 40) & (at < 35 * 40)
    assert not result.mask[lost, 50].any()
    assert result.mask[~lost, 50].all()
    assert result.mask[:, 51].all()
    assert np.allclose(result.points[~lost, 50, 0], (at / 200)[~lost], atol=1e-3)


@pytest.mark.parametrize("config", [CONFIG, FeatureConfig(frames=32)])
def test_masked_garbage_never_reaches_features(config: FeatureConfig) -> None:
    base = hide(sequence(1), slice(10, 14), slice(None))
    zeroed = edited(base, points=np.where(base.mask[..., None], base.points, 0))
    a, b = prepare(base, config), prepare(zeroed, config)
    assert np.array_equal(a.points, b.points)
    assert np.array_equal(svm_features(a), svm_features(b))


def test_missing_shoulder_frames_are_bridged_but_missing_shoulders_are_rejected() -> None:
    base = sequence()
    some = prepare(hide(base, slice(5, 12), 11), CONFIG)
    full = prepare(base, CONFIG)
    assert np.abs(some.points - full.points)[some.mask & full.mask].max() < 0.2
    with pytest.raises(InvalidSequence) as error:
        prepare(hide(base, slice(None), 11), CONFIG)
    assert error.value.code == "no_shoulders"


def test_coincident_shoulders_are_rejected() -> None:
    base = sequence()
    points = base.points.copy()
    points[:, 12] = points[:, 11]
    with pytest.raises(InvalidSequence, match="vai"):
        prepare(edited(base, points=points), CONFIG)


def test_no_hands_short_and_long_sequences_have_reasons() -> None:
    base = sequence()
    cases = {
        "no_hands": hide(base, slice(None), slice(NUM_POSE, None)),
        "too_short": base.slice(0, 5),
        "too_long": edited(base, t_ms=np.linspace(0, 20_001, len(base)).astype(np.int64)),
    }
    for code, value in cases.items():
        with pytest.raises(InvalidSequence) as error:
            prepare(value, CONFIG)
        assert error.value.code == code
    dense = edited(base, t_ms=np.arange(len(base), dtype=np.int64))
    with pytest.raises(InvalidSequence) as error:
        prepare(dense, CONFIG)
    assert error.value.code == "too_short"


def test_clip_as_long_as_the_corpus_maximum_is_kept_whole() -> None:
    long = moving_line(list(range(0, 17_481, 40)))
    result = prepare(long, CONFIG)
    assert result.dt_s * (CONFIG.frames - 1) == pytest.approx(17.48)
    assert result.points[-1, 50, 0] == pytest.approx(1748 / 20, rel=1e-3)


def test_frames_without_hands_at_both_ends_do_not_change_the_result() -> None:
    base = sequence()
    inner = base.slice(10, len(base) - 8)
    masked = hide(hide(base, slice(0, 10), slice(NUM_POSE, None)), slice(-8, None), slice(25, None))
    a, b = prepare(inner, CONFIG), prepare(masked, CONFIG)
    # Tâm và cỡ vai của clip dài lấy trung vị trên nhiều frame hơn nên chỉ gần bằng.
    assert a.dt_s == pytest.approx(b.dt_s)
    assert np.abs(a.points - b.points).max() < 0.05


def test_absurd_coordinates_count_as_missing_without_overflow() -> None:
    base = sequence()
    points = base.points.copy()
    points[3, 60] = [3e38, -3e38, 0]
    result = prepare(edited(base, points=points), CONFIG)
    assert np.isfinite(result.points).all()
    assert np.array_equal(result.points, prepare(hide(base, 3, 60), CONFIG).points)


def test_channels_match_definition_and_batch_equals_single() -> None:
    items = [prepare(sequence(label, label), CONFIG) for label in range(3)]
    batch = network_channels(
        np.stack([p.points for p in items]),
        np.stack([p.mask for p in items]),
        np.array([p.dt_s for p in items]),
        CONFIG,
    )
    assert batch.shape == (3, channel_count(CONFIG), CONFIG.frames, 67)
    assert batch.dtype == np.float32
    for i, item in enumerate(items):
        assert np.array_equal(batch[i], network_channels(item.points, item.mask, item.dt_s, CONFIG))
    p, m = items[0].points, items[0].mask
    t, v = 20, 50
    assert m[t, v] and m[t - 1, v] and m[t, 46]
    assert batch[0, 2, t, v] == pytest.approx((p[t, v, 0] - p[t - 1, v, 0]) / items[0].dt_s)
    assert batch[0, 5, t, v] == pytest.approx(p[t, v, 1] - p[t, 46, 1])
    assert np.array_equal(batch[0, 6].astype(bool), m)
    assert (batch[0, :6][:, ~m] == 0).all()


def test_static_hold_has_zero_velocity_and_finite_svm_features() -> None:
    base = sequence()
    still = np.repeat(base.points[20:21], len(base), axis=0)
    mask = np.repeat(base.mask[20:21], len(base), axis=0)
    held = prepare(edited(base, points=still, mask=mask), CONFIG)
    channels = network_channels(held.points, held.mask, held.dt_s, CONFIG)
    assert np.abs(channels[2:4]).max() < 1e-2
    assert np.isfinite(svm_features(held)).all()


def test_svm_features_ignore_an_absent_hand_and_see_a_present_one() -> None:
    config = FeatureConfig(frames=32)
    two_handed = next(s for s in map(sequence, range(20)) if s.mask[:, LEFT_HAND_SLICE].any())
    with_hand = svm_features(prepare(two_handed, config))
    without = svm_features(prepare(hide(two_handed, slice(None), LEFT_HAND_SLICE), config))
    assert np.isfinite(without).all()
    assert not np.allclose(with_hand, without)


def test_config_round_trip_and_rejects_other_versions() -> None:
    data = FeatureConfig(frames=32, use_z=True).to_json()
    assert FeatureConfig.from_json({**data, "model.width": 3}) == FeatureConfig(
        frames=32, use_z=True
    )
    with pytest.raises(ValueError, match="version"):
        FeatureConfig.from_json({**data, "feature.version": "feat-0"})
    with pytest.raises(ValueError, match="thiếu"):
        FeatureConfig.from_json({k: v for k, v in data.items() if k != "feature.use_z"})


def test_graph_is_one_connected_tree_and_hands_use_their_own_wrist() -> None:
    for node in range(67):
        for _ in range(67):
            node = PARENT[node]
        assert node == 0
    assert set(LOCAL_REFERENCE[25:46]) == {25}
    assert set(LOCAL_REFERENCE[46:67]) == {46}
    graph = adjacency()
    assert graph.shape == (3, 67, 67)
    # 66 cạnh cây + 2 cạnh thêm (hai chiều) ở mỗi hướng
    assert (graph[1] > 0).sum() == (graph[2] > 0).sum() == 66 + 4
    assert np.array_equal(graph[1] > 0, (graph[2] > 0).T)
    assert set(np.round(graph.sum(axis=2), 5).ravel()) <= {0.0, 1.0}


def test_channels_are_zero_when_a_point_or_its_reference_is_missing() -> None:
    points = np.full((8, 67, 3), 5, dtype=np.float32)
    points[:, :, 0] += np.arange(8)[:, None]
    mask = np.ones((8, 67), dtype=np.bool_)
    mask[3, 46] = False  # cổ tay phải mất ở mẫu 3
    points[~mask] = 0
    channels = network_channels(points, mask, 0.1, CONFIG)
    assert channels[2, 1:3, 46] == pytest.approx([10, 10])
    assert channels[2:4, 3:5, 46].tolist() == [[0, 0], [0, 0]]  # không nhảy về/từ gốc toạ độ
    assert channels[2, 5, 46] == pytest.approx(10)
    assert (channels[4:6, 3, 46:] == 0).all()
    assert channels[6, 3, 47] == 1
