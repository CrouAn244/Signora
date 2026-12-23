"""Tay nghỉ còn thấy trong khung ở hai đầu không được chiếm chỗ của ký hiệu."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from signora.contracts.codec import NUM_POSE
from signora.contracts.sequence import KeypointArrays
from signora.features import FeatureConfig, InvalidSequence, Prepared, prepare
from tests.segmentation.skeleton import DOWN, UP, Script

CONFIG = FeatureConfig()
RAISED_REST = np.array([-0.3, 1.3])  # tay đan trước bụng: chưa xuống dưới hông


def span_ms(arrays: KeypointArrays, config: FeatureConfig = CONFIG) -> float:
    return prepare(arrays, config).dt_s * (config.frames - 1) * 1000


def untrimmed(arrays: KeypointArrays) -> Prepared:
    """Kết quả khi không cắt: ngưỡng cao tới mức không chuyển động nào đạt."""
    return prepare(arrays, replace(CONFIG, motion_start_speed=1e9))


def test_lowered_hands_at_both_ends_are_dropped() -> None:
    bare = Script().sign().build()
    padded = Script().hold(1000).sign().hold(1500).build()
    assert span_ms(padded) == pytest.approx(span_ms(bare), abs=70)
    # Vị trí cổ tay phải theo thời gian phải trùng với clip sát ký hiệu.
    a, b = prepare(bare, CONFIG).points[:, 46], prepare(padded, CONFIG).points[:, 46]
    assert np.abs(a - b).mean() < 0.1


@pytest.mark.parametrize("rest_ms", [600, 1000, 3000])
def test_raised_still_hands_keep_only_the_hold_margin(rest_ms: int) -> None:
    def script(ms: int) -> KeypointArrays:
        signing = Script(start=RAISED_REST).hold(ms).move(UP, 300).wave(900)
        return signing.move(RAISED_REST, 300).hold(ms).build(noise=0.005)

    signed_ms = 1500
    # Phép đo tốc độ nhìn lùi 100 ms nên cuối đoạn có thể giữ thêm chừng đó.
    assert signed_ms <= span_ms(script(rest_ms)) <= signed_ms + 2 * CONFIG.hold_ms + 100


def test_final_meaningful_hold_survives_and_short_holds_are_untouched() -> None:
    short = Script().move(UP, 300).wave(900).hold(CONFIG.hold_ms - 40).build()
    assert span_ms(short) == pytest.approx(float(short.t_ms[-1]), abs=70)
    long = prepare(Script().move(UP, 300).wave(900).hold(2000).build(), CONFIG)
    still = np.abs(np.diff(long.points[:, 46, :2], axis=0)).max(axis=1) < 1e-3
    held_ms = still[::-1].argmin() * long.dt_s * 1000
    assert CONFIG.hold_ms - 40 <= held_ms <= CONFIG.hold_ms + 100


def test_hold_in_the_middle_is_never_cut() -> None:
    script = Script(start=UP).wave(600).hold(1500).wave(600).build()
    assert span_ms(script) == pytest.approx(float(script.t_ms[-1]), abs=70)


@pytest.mark.parametrize("start", [UP, DOWN, RAISED_REST])
def test_fully_static_sequence_is_unchanged_and_not_an_error(start: NDArray[np.float64]) -> None:
    still = Script(start=start).hold(1500).build(noise=0.003)
    kept = prepare(still, CONFIG)
    assert np.array_equal(kept.points, untrimmed(still).points)
    assert kept.dt_s * (CONFIG.frames - 1) == pytest.approx(1.5, abs=0.04)


def test_motion_shorter_than_a_valid_clip_does_not_trim() -> None:
    """Một cú giật landmark 1 frame không được biến thành 'ký hiệu'."""
    still = Script(start=UP).hold(2000).build()
    points = still.points.copy()
    points[30, 46:, 0] += 0.2
    glitch = replace(still, points=points)
    assert span_ms(glitch) == pytest.approx(2000, abs=40)


def test_glitch_while_resting_does_not_count_as_the_start_of_the_sign() -> None:
    base = Script(start=RAISED_REST).hold(1500).move(UP, 300).wave(900).build()
    points = base.points.copy()
    points[5, 46:, 0] += 0.2
    assert span_ms(replace(base, points=points)) == pytest.approx(span_ms(base), abs=1)


def test_slow_onset_joined_to_fast_motion_is_kept() -> None:
    slow_ms, distance = 600, 0.27  # 0,45 vai/giây: dưới ngưỡng bắt đầu, trên ngưỡng yên
    slow = Script(start=UP).hold(800).move(UP + np.array([distance, 0]), slow_ms).wave(900).build()
    assert span_ms(slow) >= slow_ms + 900


def test_hands_hidden_then_resting_then_signing() -> None:
    """Ghép hai quy ước: bỏ phần không thấy tay, rồi bỏ phần tay nghỉ còn thấy."""
    base = Script().hold(1000).sign().hold(1000).build()
    mask = base.mask.copy()
    mask[:10, NUM_POSE:] = mask[-10:, NUM_POSE:] = False
    hidden = replace(base, points=np.where(mask[..., None], base.points, 0), mask=mask)
    assert np.array_equal(prepare(hidden, CONFIG).points, prepare(base, CONFIG).points)


def test_rejections_keep_their_reason_with_rest_around() -> None:
    base = Script().hold(1000).sign().hold(1000).build()

    def without(points: object) -> KeypointArrays:
        mask = base.mask.copy()
        mask[:, points] = False  # type: ignore[index]
        return replace(base, mask=mask)

    cases = {
        "no_hands": without(slice(NUM_POSE, None)),
        "no_shoulders": without(11),
        "too_long": replace(base, t_ms=np.linspace(0, 20_001, len(base)).astype(np.int64)),
        "too_short": base.slice(0, 5),
    }
    for code, value in cases.items():
        with pytest.raises(InvalidSequence) as error:
            prepare(value, CONFIG)
        assert error.value.code == code


def test_trimming_never_creates_a_new_rejection() -> None:
    """Bàn tay chỉ thấy lúc nghỉ, mất dấu khi ký: giữ quy ước cũ thay vì báo lỗi."""
    base = Script(start=RAISED_REST).hold(600).move(UP, 300).wave(900).build()
    mask = base.mask.copy()
    mask[14:-2, NUM_POSE:] = False
    blurred = replace(base, points=np.where(mask[..., None], base.points, 0), mask=mask)
    assert np.array_equal(prepare(blurred, CONFIG).mask, untrimmed(blurred).mask)


def test_shifted_clock_and_frame_rate_do_not_change_the_cut() -> None:
    base = Script().hold(700).sign().hold(700).build()
    later = replace(base, t_ms=base.t_ms + 123_456)
    assert np.array_equal(prepare(base, CONFIG).points, prepare(later, CONFIG).points)
    slow = Script(fps=15).hold(700).sign().hold(700).build()
    assert span_ms(slow) == pytest.approx(span_ms(base), abs=140)
