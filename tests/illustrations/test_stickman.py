from itertools import pairwise

import numpy as np
import pytest
from numpy.typing import NDArray

from ml.illustrations.stickman import (
    BROWS,
    EYES,
    IRISES,
    LIPS,
    OVAL,
    RIGHT_COLORS,
    draw_stickman,
)
from signora.keypoints import RawLandmarks
from tests.illustrations.synthetic import CENTRE, HEIGHT, SHOULDER, WIDTH, person

pytest.importorskip("cv2")


def _frame(right: tuple[float, float] | None, left: tuple[float, float] | None) -> RawLandmarks:
    return {name: block[0] for name, block in person([right], [left]).items()}


def _centre(image: NDArray[np.uint8], warm: bool) -> NDArray[np.float64] | None:
    """Trọng tâm các pixel cam (tay phải) hoặc xanh (tay trái), theo x, y."""
    blue, red = image[..., 0].astype(int), image[..., 2].astype(int)
    spot = (red - blue > 100) if warm else (blue - red > 100)
    rows, columns = np.nonzero(spot)
    return np.array([columns.mean(), rows.mean()]) if len(rows) else None


def test_hands_land_on_their_pixels_without_flip() -> None:
    right, left = (-1.2, 0.3), (1.0, 1.0)
    image = draw_stickman(_frame(right, left), WIDTH, HEIGHT)
    assert image.shape == (HEIGHT, WIDTH, 3)
    for place, warm in ((right, True), (left, False)):
        found = _centre(image, warm)
        assert found is not None
        # Bàn tay hướng lên từ cổ tay, nên trọng tâm nằm ngay trên cổ tay.
        assert np.allclose(found, CENTRE + SHOULDER * np.array(place) + [0, -12], atol=7)


def test_non_square_image_keeps_both_axes() -> None:
    raw = _frame((-1.2, 0.3), None)
    wide = draw_stickman(raw, 2 * WIDTH, HEIGHT)
    found = _centre(wide, True)
    assert found is not None
    assert abs(found[0] - 2 * (CENTRE[0] - 1.2 * SHOULDER)) < 10
    assert abs(found[1] - (CENTRE[1] + 0.3 * SHOULDER - 12)) < 8


def test_missing_hand_is_not_drawn_at_origin() -> None:
    image = draw_stickman(_frame((-1.0, 0.3), None), WIDTH, HEIGHT)
    assert _centre(image, False) is None
    assert (image[:20, :20] == 255).all()


def test_point_outside_image_is_clipped() -> None:
    raw = _frame((-1.0, 0.3), (1.0, 0.3))
    raw["left_hand"][:, 0] += 900.0
    assert draw_stickman(raw, WIDTH, HEIGHT).shape == (HEIGHT, WIDTH, 3)


def test_face_landmarks_replace_pose_face() -> None:
    raw = _frame((-1.0, 1.0), None)
    without = draw_stickman(raw, WIDTH, HEIGHT)
    raw["face"][:] = 0.5
    raw["face"][list(OVAL), :2] = [0.9, 0.9]
    raw["face"][61, :2], raw["face"][146, :2] = (0.80, 0.05), (0.95, 0.05)
    with_face = draw_stickman(raw, WIDTH, HEIGHT)
    region = np.s_[8:16, 260:300]
    assert (without[region] == 255).all() and (with_face[region] != 255).any()
    # Có mặt chi tiết thì không vẽ thêm mặt thô của pose.
    mouth = np.s_[int(CENTRE[1] - 0.4 * SHOULDER), int(CENTRE[0])]
    assert (without[mouth] != 255).any() and (with_face[mouth] == 255).all()


def test_each_finger_has_its_own_colour() -> None:
    image = draw_stickman(_frame((-0.5, 1.0), None), WIDTH * 2, HEIGHT * 2)
    seen = {tuple(int(v) for v in pixel) for pixel in image.reshape(-1, 3)}
    assert set(RIGHT_COLORS) <= seen


def test_face_indices_match_mediapipe() -> None:
    vision = pytest.importorskip("mediapipe.tasks.python.vision.face_landmarker")
    table = vision.FaceLandmarksConnections

    def edges(paths: tuple[tuple[int, ...], ...]) -> set[frozenset[int]]:
        return {frozenset(pair) for path in paths for pair in pairwise(path)}

    def official(*names: str) -> set[frozenset[int]]:
        return {frozenset((c.start, c.end)) for name in names for c in getattr(table, name)}

    assert edges(LIPS) == official("FACE_LANDMARKS_LIPS")
    assert edges(EYES) == official("FACE_LANDMARKS_LEFT_EYE", "FACE_LANDMARKS_RIGHT_EYE")
    assert edges(BROWS) == official("FACE_LANDMARKS_LEFT_EYEBROW", "FACE_LANDMARKS_RIGHT_EYEBROW")
    assert edges((OVAL,)) == official("FACE_LANDMARKS_FACE_OVAL")
    assert IRISES == (468, 473)
