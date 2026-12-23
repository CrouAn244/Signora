import itertools

import numpy as np
import pytest

from ml.illustrations.steps import (
    MAX_STEPS,
    MIN_GAP_MS,
    StepError,
    check_frames,
    plan_steps,
)
from tests.illustrations.synthetic import THREE_HOLDS, arrays, path, person


def _gaps(frames: tuple[int, ...], fps: float = 25) -> list[float]:
    return [(b - a) * 1000 / fps for a, b in itertools.pairwise(frames)]


def test_holds_are_chosen_and_rest_is_not() -> None:
    plan = plan_steps(arrays(person(THREE_HOLDS)))
    # Ba lần dừng: frame 16-23, 32-39, 48-55; trước 8 và sau 64 là tay hạ.
    for first, last in ((15, 24), (31, 40), (47, 56)):
        assert any(first <= i <= last for i in plan.frames), (first, plan.frames)
    assert all(9 <= i <= 63 for i in plan.frames)
    assert 3 <= len(plan.frames) <= MAX_STEPS
    assert min(_gaps(plan.frames)) >= MIN_GAP_MS
    assert not plan.static and plan.clear_rate == 1.0


def test_reversal_without_a_hold_is_a_step() -> None:
    zigzag = path(((-0.8, 0.2), 3), ((0.6, 0.2), 10), ((-0.8, 0.2), 10), ((0.6, 0.2), 10))
    frames = plan_steps(arrays(person(zigzag))).frames
    assert any(abs(i - 12) <= 1 for i in frames) and any(abs(i - 22) <= 1 for i in frames)


def test_many_holds_stay_within_five_and_spaced() -> None:
    legs = [((-0.8, 0.1), 6)]
    for i in range(9):
        spot = (0.5 if i % 2 == 0 else -0.8, 0.1 + 0.08 * i)
        legs += [(spot, 5), (spot, 5)]
    frames = plan_steps(arrays(person(path(*legs)))).frames
    assert len(frames) == MAX_STEPS
    assert min(_gaps(frames)) >= 400


def test_uniform_circle_is_spread_over_the_motion() -> None:
    angle = np.linspace(0, 4 * np.pi, 60)
    circle = [(0.5 * np.cos(a), 0.5 + 0.4 * np.sin(a)) for a in angle]
    plan = plan_steps(arrays(person(circle)))
    assert not plan.static
    assert plan.frames[0] < 20 and plan.frames[-1] >= 40
    assert min(_gaps(plan.frames)) >= 300


def test_static_clip_is_flagged_and_evenly_spaced() -> None:
    rng = np.random.default_rng(1)
    still = [(-0.3 + x, 0.4 + y) for x, y in rng.normal(0, 0.003, (50, 2))]
    plan = plan_steps(arrays(person(still)))
    assert plan.static
    assert len(plan.frames) == 3
    assert abs(plan.frames[1] - 25) <= 2
    assert plan.frames[0] <= 13 and plan.frames[2] >= 36


def test_frames_with_a_lost_hand_are_never_chosen() -> None:
    lost = {*range(17, 24), *range(33, 36)}  # mất đúng trong hai lần dừng
    track = [None if i in lost else p for i, p in enumerate(THREE_HOLDS)]
    plan = plan_steps(arrays(person(track)))
    assert not lost & set(plan.frames)
    assert 0.7 < plan.clear_rate < 0.95


def test_briefly_hidden_second_hand_makes_frame_unusable() -> None:
    still_left = [None if 32 <= i < 38 else (0.6, 0.5) for i in range(len(THREE_HOLDS))]
    plan = plan_steps(arrays(person(THREE_HOLDS, still_left)))
    assert not set(range(32, 38)) & set(plan.frames)
    assert not plan.usable[34]
    # Tay trái không bao giờ xuất hiện thì không được coi là mất tay.
    one_hand = plan_steps(arrays(person(THREE_HOLDS, [None] * len(THREE_HOLDS))))
    assert one_hand.usable[34]


@pytest.mark.parametrize(
    ("track", "code"),
    [
        ([None] * 40, "hands_lost"),
        ([(-0.3, 0.4)] * 5 + [None] * 40, "too_short"),
        ([(-0.3, 0.4)] * 3 + [None] * 30 + [(-0.3, 0.4)] * 1, "hands_lost"),
    ],
)
def test_unusable_clip_says_why(track: list[tuple[float, float] | None], code: str) -> None:
    left = [None] * len(track)
    with pytest.raises(StepError) as error:
        plan_steps(arrays(person(track, left)))
    assert error.value.code == code


def test_no_shoulders() -> None:
    raw = person(THREE_HOLDS)
    raw["pose_visibility"][:, 11] = 0.1
    with pytest.raises(StepError) as error:
        plan_steps(arrays(raw))
    assert error.value.code == "no_body"


def test_result_does_not_depend_on_image_scale() -> None:
    clip = arrays(person(THREE_HOLDS))
    big = type(clip)(clip.points, clip.mask, clip.t_ms, clip.width * 4, clip.height * 4)
    assert plan_steps(big).frames == plan_steps(clip).frames


def test_check_frames() -> None:
    track = [None if i == 30 else p for i, p in enumerate(THREE_HOLDS)]
    clip = arrays(person(track, [None] * len(track)))
    assert check_frames([10, 20, 40], clip) == (10, 20, 40)
    for wrong in ([10, 20], [10, 20, 21], [20, 10, 40], [10, 30, 40], [10, 20, 999], [1] * 6):
        with pytest.raises(StepError):
            check_frames(wrong, clip)
