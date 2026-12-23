from types import SimpleNamespace

import numpy as np
import pytest

from signora.contracts.sequence import KeypointArrays, decode_frames, encode_frames
from signora.keypoints import RAW_SHAPES, project
from signora.keypoints.extractor import raw_from_result
from tests.keypoints.kp_fixtures import points, raw_frame


def test_order_is_pose_left_right() -> None:
    raw = raw_frame()
    result, mask = project(raw)
    assert result.dtype == np.float32
    assert mask.dtype == np.bool_
    assert mask.all()
    np.testing.assert_array_equal(result[0:25], raw["pose"][:25])
    np.testing.assert_array_equal(result[25:46], raw["left_hand"])
    np.testing.assert_array_equal(result[46:67], raw["right_hand"])


def test_low_visibility_and_nonfinite_points_are_masked_and_zero() -> None:
    raw = raw_frame(right=False)
    raw["pose_visibility"][15] = 0.49
    raw["pose_visibility"][16] = 0.5
    raw["pose_visibility"][13] = np.nan
    raw["pose_visibility"][30] = 0.0  # điểm chân, ngoài 25 điểm pose dùng
    raw["left_hand"][3, 1] = np.inf
    result, mask = project(raw)
    expected = np.ones(67, dtype=bool)
    expected[[13, 15, 25 + 3]] = False
    expected[46:] = False
    np.testing.assert_array_equal(mask, expected)
    assert (result[~mask] == 0).all()
    assert (result[16] == raw["pose"][16]).all()


def test_no_person_gives_empty_mask() -> None:
    raw = {name: np.full(shape, np.nan, np.float32) for name, shape in RAW_SHAPES.items()}
    result, mask = project(raw)
    assert not mask.any()
    assert (result == 0).all()


def test_projecting_sequence_equals_projecting_each_frame_and_survives_wire() -> None:
    frames = [raw_frame(i, left=i % 2 == 0, right=i % 3 == 0) for i in range(6)]
    stacked = {name: np.stack([f[name] for f in frames]) for name in RAW_SHAPES}
    before = {name: value.copy() for name, value in stacked.items()}
    result, mask = project(stacked)
    for i, frame in enumerate(frames):
        single, single_mask = project(frame)
        np.testing.assert_array_equal(result[i], single)
        np.testing.assert_array_equal(mask[i], single_mask)
    for name in RAW_SHAPES:
        np.testing.assert_array_equal(stacked[name], before[name])  # không sửa đầu vào
    arrays = KeypointArrays(result, mask, np.arange(6, dtype=np.int64) * 33, 640, 480)
    decoded = decode_frames(encode_frames(arrays), 640, 480)
    np.testing.assert_array_equal(decoded.points, result)
    np.testing.assert_array_equal(decoded.mask, mask)


def fake_result(**changes: object) -> SimpleNamespace:
    fields: dict[str, object] = {
        "pose_landmarks": points(33, 100),
        "pose_world_landmarks": points(33, 200),
        "left_hand_landmarks": points(21, 300),
        "right_hand_landmarks": [],
        "left_hand_world_landmarks": points(21, 500),
        "right_hand_world_landmarks": [],
        "face_landmarks": points(478, 1000),
    }
    return SimpleNamespace(**(fields | changes))


def test_raw_from_result_keeps_sides_and_scores() -> None:
    raw = raw_from_result(fake_result())
    assert {name: value.shape for name, value in raw.items()} == RAW_SHAPES
    assert raw["left_hand"][2].tolist() == [302, -302, 0.5]
    assert np.isnan(raw["right_hand"]).all()
    assert raw["pose_visibility"][0] == pytest.approx(0.9)
    assert raw["pose_presence"][0] == pytest.approx(0.7)
    _, mask = project(raw)
    assert mask[25:46].all()
    assert not mask[46:].any()


def test_missing_visibility_masks_pose_and_wrong_count_is_rejected() -> None:
    raw = raw_from_result(fake_result(pose_landmarks=points(33, 0, visibility=None)))
    assert not project(raw)[1][:25].any()
    with pytest.raises(RuntimeError, match="left_hand"):
        raw_from_result(fake_result(left_hand_landmarks=points(20, 0)))
