import dataclasses
from collections.abc import Sequence

import numpy as np
import pytest

from signora.contracts.bundle import SegmentationConfig
from signora.contracts.interfaces import Segment, Segmenter
from signora.contracts.sequence import KeypointArrays
from signora.segmentation import MotionMeter, PauseSegmenter
from signora.segmentation.segmenter import PREROLL_MS
from tests.segmentation.skeleton import DOWN, HEIGHT, UP, WIDTH, Script, arrays

CONFIG = SegmentationConfig()


def _run(
    sequence: KeypointArrays,
    config: SegmentationConfig = CONFIG,
    chunks: Sequence[int] | int = 10_000,
    flush: bool = True,
) -> list[Segment]:
    segmenter: Segmenter = PauseSegmenter(config, sequence.width, sequence.height)
    out: list[Segment] = []
    start, i = 0, 0
    while start < len(sequence):
        size = chunks if isinstance(chunks, int) else chunks[i % len(chunks)]
        out += segmenter.push(sequence.slice(start, start + size))
        start, i = start + size, i + 1
    return out + (segmenter.flush() if flush else [])


def _ranges(segments: Sequence[Segment]) -> list[tuple[int, int]]:
    return [(int(s.sequence.t_ms[0]), int(s.sequence.t_ms[-1])) for s in segments]


def _mask(sequence: KeypointArrays, start_ms: int, stop_ms: int, joints: slice) -> KeypointArrays:
    mask, points = sequence.mask.copy(), sequence.points.copy()
    hit = (sequence.t_ms >= start_ms) & (sequence.t_ms < stop_ms)
    mask[np.flatnonzero(hit), joints] = False
    points[~mask] = 0
    return dataclasses.replace(sequence, mask=mask, points=points)


def _drop(sequence: KeypointArrays, start_ms: int, stop_ms: int) -> KeypointArrays:
    keep = (sequence.t_ms < start_ms) | (sequence.t_ms >= stop_ms)
    return KeypointArrays(
        sequence.points[keep], sequence.mask[keep], sequence.t_ms[keep], WIDTH, HEIGHT
    )


HANDS = slice(13, None)  # khuỷu, cổ tay và hai bàn tay; vai và hông vẫn thấy
ALL = slice(0, None)


def _mixed() -> KeypointArrays:
    """Nhiều tình huống trong một phiên: lặp từ, mất dấu, gap, đoạn quá dài, đang dở lúc hết."""
    script = Script().hold(700).sign().hold(800).sign().hold(900)
    loss = script.now
    script.sign(1500).hold(700).move(UP, 300).wave(9000).move(DOWN, 300).hold(600).sign(1200)
    gap = script.now
    script.hold(900).move(UP, 300).wave(600)
    sequence = _mask(script.build(noise=0.004), loss + 700, loss + 900, HANDS)
    return _drop(sequence, gap + 100, gap + 700)


def test_two_repeated_signs_give_two_segments() -> None:
    script = Script().hold(600)
    truth = []
    for _ in range(2):
        start = script.now
        script.sign()
        truth.append((start, script.now))
        script.hold(800)
    segments = _run(script.build(noise=0.004))
    assert [s.segment_id for s in segments] == [0, 1]
    for (start, stop), (want_start, want_stop) in zip(_ranges(segments), truth, strict=True):
        assert abs(start - want_start) <= 150
        assert abs(stop - want_stop) <= 200
    for segment, (_, stop) in zip(segments, _ranges(segments), strict=True):
        wait = segment.decided_t_ms - stop
        assert CONFIG.min_pause_ms <= wait <= CONFIG.min_pause_ms + 50


def test_segment_is_emitted_before_flush() -> None:
    script = Script().hold(300).sign().hold(800)
    assert len(_run(script.build(), flush=False)) == 1


@pytest.mark.parametrize("chunks", [1, 7, 30, "random"])
def test_chunking_does_not_change_anything(chunks: int | str) -> None:
    sequence = _mixed()
    config = SegmentationConfig(max_segment_ms=4000)
    whole = _run(sequence, config)
    sizes: Sequence[int] | int
    if isinstance(chunks, str):
        sizes = np.random.default_rng(3).integers(1, 45, 200).tolist()
    else:
        sizes = chunks
    parts = _run(sequence, config, sizes)
    assert len(whole) >= 6
    assert [(s.segment_id, s.decided_t_ms) for s in parts] == [
        (s.segment_id, s.decided_t_ms) for s in whole
    ]
    for left, right in zip(parts, whole, strict=True):
        np.testing.assert_array_equal(left.sequence.points, right.sequence.points)
        np.testing.assert_array_equal(left.sequence.mask, right.sequence.mask)
        np.testing.assert_array_equal(left.sequence.t_ms, right.sequence.t_ms)


@pytest.mark.parametrize("fps", [10, 24, 30, 60])
def test_frame_rate_does_not_change_segment_count(fps: float) -> None:
    script = Script(fps).hold(600).sign().hold(800).sign().hold(800)
    assert len(_run(script.build(noise=0.004))) == 2


def test_static_hold_inside_sign_is_not_cut() -> None:
    script = Script().hold(500).move(UP, 300).wave(600).hold(400).wave(600).move(DOWN, 300)
    assert len(_run(script.hold(800).build())) == 1


def test_long_hold_is_a_pause() -> None:
    script = Script().hold(500).move(UP, 300).wave(600).hold(700).wave(600).move(DOWN, 300)
    assert len(_run(script.hold(800).build())) == 2


def test_slow_drift_does_not_cancel_pause() -> None:
    slow = 0.45  # giữa stop_speed và start_speed
    script = Script().hold(500).move(UP, 300).wave(900).hold(200)
    script.move(UP + np.array([0.0, slow * 0.6]), 600)
    assert len(_run(script.build(), flush=False)) == 1


def test_hysteresis_needs_start_speed() -> None:
    script = Script(start=UP).hold(400).move(UP + np.array([0.0, 0.45]), 1000).hold(800)
    assert _run(script.build()) == []


@pytest.mark.parametrize("joints", [HANDS, ALL])
def test_short_tracking_loss_does_not_cut(joints: slice) -> None:
    script = Script().hold(500)
    start = script.now
    sequence = script.sign(1800).hold(800).build()
    lost = _mask(sequence, start + 900, start + 1200, joints)
    assert len(_run(lost)) == 1


def test_long_tracking_loss_ends_at_last_seen_frame() -> None:
    script = Script().hold(500)
    start = script.now
    sequence = script.sign(3000).hold(800).build()
    lost_at = start + 1200
    segments = _run(_mask(sequence, lost_at, lost_at + 1000, HANDS))
    assert len(segments) == 2
    first, second = _ranges(segments)
    assert lost_at - 50 <= first[1] <= lost_at + 50
    assert second[0] >= lost_at


def test_missing_points_are_not_read_as_origin() -> None:
    """Tay nháy mất/hiện liên tục khi giữ yên không được tạo tốc độ từ toạ độ 0."""
    sequence = Script(start=UP).hold(3000).build()
    mask, points = sequence.mask.copy(), sequence.points.copy()
    mask[::3, 46:] = False
    mask[1::4, 16] = False
    points[~mask] = 0
    assert _run(dataclasses.replace(sequence, mask=mask, points=points)) == []


def test_frame_gap_closes_segment() -> None:
    script = Script().hold(500)
    start = script.now
    sequence = script.sign(2400).hold(800).build()
    cut = start + 1200
    short = _run(_drop(sequence, cut, cut + CONFIG.max_gap_ms - 60))
    assert len(short) == 1
    long = _run(_drop(sequence, cut, cut + CONFIG.max_gap_ms + 100))
    assert len(long) == 2
    assert _ranges(long)[0][1] < cut
    assert long[0].decided_t_ms >= cut + CONFIG.max_gap_ms + 100
    assert (np.diff(long[1].sequence.t_ms) <= CONFIG.max_gap_ms).all()


def test_hand_leaving_frame_ends_word() -> None:
    script = Script().hold(400).move(UP, 300).wave(900)
    edge = np.array([-3.15, 0.6])  # x = 10 px
    left = script.move(edge, 400).now
    sequence = script.hold(900).build()
    segments = _run(_mask(sequence, left, left + 5000, slice(46, None)), flush=False)
    segments_all = _run(_mask(sequence, left, left + 5000, HANDS), flush=False)
    assert len(segments) == len(segments_all) == 1
    assert abs(_ranges(segments_all)[0][1] - left) <= 120


def test_retraction_after_final_hold_is_not_a_word() -> None:
    script = Script().hold(400).move(UP, 300).wave(900).hold(900).move(DOWN, 450).hold(900)
    assert len(_run(script.build())) == 1


def test_short_twitch_is_ignored() -> None:
    script = Script(start=UP).hold(500).move(UP + np.array([0.12, 0.0]), 100).hold(900)
    assert _run(script.build()) == []


def test_standing_still_with_jitter_emits_nothing() -> None:
    for start in (UP, DOWN):
        assert _run(Script(start=start).hold(8000).build(noise=0.006)) == []


def test_fidgeting_with_lowered_hands_emits_nothing() -> None:
    script = Script().hold(400).wave(3000, size=0.1).hold(600)
    script.positions = [p + np.array([0.0, 0.3]) for p in script.positions]
    assert _run(script.build()) == []


def test_flickering_lowered_hand_does_not_block_decision() -> None:
    meter = MotionMeter(WIDTH, HEIGHT, max_gap_ms=400)
    sequence = _mask(Script().hold(300).build(), 200, 5000, HANDS)
    motions = [
        meter.update(sequence.points[i], sequence.mask[i], int(sequence.t_ms[i]))
        for i in range(len(sequence))
    ]
    assert motions[-1].certain and motions[-1].speed == 0
    raised = MotionMeter(WIDTH, HEIGHT, max_gap_ms=400)
    sequence = _mask(Script(start=UP).hold(300).build(), 200, 5000, HANDS)
    for i in range(len(sequence)):
        last = raised.update(sequence.points[i], sequence.mask[i], int(sequence.t_ms[i]))
    assert not last.certain


def test_caller_may_reuse_its_buffer() -> None:
    sequence = Script().hold(400).sign().hold(700).build()
    expected = _run(sequence)
    segmenter = PauseSegmenter(CONFIG, WIDTH, HEIGHT)
    got: list[Segment] = []
    points, mask = sequence.points[:1].copy(), sequence.mask[:1].copy()
    for i in range(len(sequence)):
        points[0], mask[0] = sequence.points[i], sequence.mask[i]
        got += segmenter.push(KeypointArrays(points, mask, sequence.t_ms[i : i + 1], WIDTH, HEIGHT))
    np.testing.assert_array_equal(got[0].sequence.points, expected[0].sequence.points)
    np.testing.assert_array_equal(got[0].sequence.mask, expected[0].sequence.mask)


def test_max_segment_splits_without_losing_frames() -> None:
    script = Script().hold(400).move(UP, 300).wave(9000).move(DOWN, 300).hold(800)
    config = SegmentationConfig(max_segment_ms=3000)
    sequence = script.build()
    segments = _run(sequence, config)
    assert len(segments) == 4
    assert all(stop - start <= 3000 for start, stop in _ranges(segments))
    joined = np.concatenate([s.sequence.t_ms for s in segments])
    inside = (sequence.t_ms >= joined[0]) & (sequence.t_ms <= joined[-1])
    np.testing.assert_array_equal(joined, sequence.t_ms[inside])


def test_flush_reset_and_ids() -> None:
    script = Script().hold(400).sign().hold(700)
    dangling = script.now + 200
    sequence = script.hold(200).move(UP, 300).wave(600).build()
    segmenter = PauseSegmenter(CONFIG, WIDTH, HEIGHT)
    assert [s.segment_id for s in segmenter.push(sequence)] == [0]
    later = dataclasses.replace(sequence, t_ms=sequence.t_ms + 10_000)

    segmenter.reset()  # bỏ đoạn dở
    assert segmenter.flush() == []
    assert [s.segment_id for s in segmenter.push(later)] == [1]
    tail = segmenter.flush()
    assert [s.segment_id for s in tail] == [2]
    assert tail[0].sequence.t_ms[0] >= dangling + 10_000 - PREROLL_MS
    assert tail[0].decided_t_ms == later.t_ms[-1]
    assert segmenter.flush() == []


def test_rejects_time_going_back_and_size_change() -> None:
    sequence = Script().hold(300).build()
    segmenter = PauseSegmenter(CONFIG, WIDTH, HEIGHT)
    segmenter.push(sequence)
    with pytest.raises(ValueError, match="t_ms"):
        segmenter.push(sequence)
    segmenter.reset()
    with pytest.raises(ValueError, match="t_ms"):
        segmenter.push(sequence)
    with pytest.raises(ValueError, match="kích thước"):
        segmenter.push(dataclasses.replace(sequence, width=640, t_ms=sequence.t_ms + 9999))


def test_empty_chunk_is_harmless() -> None:
    sequence = Script().hold(300).build()
    segmenter = PauseSegmenter(CONFIG, WIDTH, HEIGHT)
    assert segmenter.push(sequence.slice(0, 0)) == []
    assert segmenter.flush() == []


def test_speed_uses_shoulder_width_and_pixel_aspect() -> None:
    """Cùng động tác theo bề rộng vai cho cùng kết quả dù khung dọc, ngang hay người đứng xa."""
    script = Script().hold(500).sign().hold(900)
    positions, t_ms = np.stack(script.positions), script.times()
    reference = _ranges(_run(arrays(positions, t_ms)))
    for size, shoulder in (((1280, 720), 120.0), ((720, 1280), 20.0)):
        other = _ranges(_run(arrays(positions, t_ms, size=size, shoulder_px=shoulder)))
        assert other == reference


def test_memory_is_bounded() -> None:
    segmenter = PauseSegmenter(SegmentationConfig(max_segment_ms=2000), WIDTH, HEIGHT)
    script = Script(start=UP).hold(20_000).wave(20_000)
    sequence = script.build()
    largest = 0
    for i in range(len(sequence)):
        segmenter.push(sequence.slice(i, i + 1))
        largest = max(largest, len(segmenter._frames))
    assert largest <= 62
    assert len(segmenter._meter._window) <= 6
