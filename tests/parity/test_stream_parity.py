"""Cổng parity S18: offline, REST và WS chunk 1/7/30 phải ra cùng ranh giới, nhãn, status."""

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from services.api.app import create_app
from services.api.engine import SegmenterFactory
from services.api.settings import Settings
from signora.contracts.codec import LEFT_HAND_SLICE, NUM_POINTS
from signora.contracts.interfaces import Prediction, Recognizer, Segment
from signora.contracts.sequence import KeypointArrays
from tests.api.support import FakeRecognizer, FakeSegmenter, serve, signs
from tests.parity.harness import Replay, offline_replay, offline_segments, rest_replay, ws_replay

SCORE_TOLERANCE = 1e-6  # cùng máy, cùng bundle: chỉ chừa sai số khi ghi số qua JSON


@dataclass(frozen=True)
class Case:
    factory: SegmenterFactory
    recognizer: Recognizer
    arrays: KeypointArrays


class Recorder:
    """Bọc recognizer để so tensor server nhận được với tensor offline."""

    def __init__(self, inner: Recognizer) -> None:
        self._inner = inner
        self.seen: list[KeypointArrays] = []

    @property
    def manifest(self) -> Any:
        return self._inner.manifest

    def predict(self, sequence: KeypointArrays, top_k: int = 3) -> Prediction:
        self.seen.append(sequence)
        return self._inner.predict(sequence, top_k)


def concat(parts: list[KeypointArrays], gaps_ms: list[int]) -> KeypointArrays:
    """Nối các đoạn, đoạn sau bắt đầu sau đoạn trước gaps_ms."""
    times, offset = [], 0
    for part, gap in zip(parts, gaps_ms, strict=True):
        times.append(part.t_ms - part.t_ms[0] + offset)
        offset = int(times[-1][-1]) + gap
    return KeypointArrays(
        np.concatenate([p.points for p in parts]),
        np.concatenate([p.mask for p in parts]),
        np.concatenate(times),
        parts[0].width,
        parts[0].height,
    )


def fake_case(_: Path) -> Case:
    words = signs((20, 0.1, 0.9), (9, 0.4, 0.8), (9, 0.4, 0.8), (31, 0.9, 0.3), (2, 0.1, 0.9))
    tail = signs((14, 0.4, 0.6)).slice(0, 12)  # kết thúc khi từ chưa xong: chỉ flush mới chốt
    # Giữa chuỗi có khoảng trống 900 ms lớn hơn max_gap_ms.
    return Case(FakeSegmenter, FakeRecognizer(), concat([words, tail], [900, 0]))


def real_case(tmp_path: Path) -> Case:
    """Segmenter và bundle SVM thật, học trên dữ liệu tổng hợp."""
    segmentation: Any = importlib.import_module("signora.segmentation")
    if not hasattr(segmentation, "PauseSegmenter"):
        pytest.skip("chưa ghép signora.segmentation")
    pytest.importorskip("sklearn")
    synthetic: Any = pytest.importorskip("ml.train.synthetic")
    build: Any = pytest.importorskip("ml.train.synthetic_bundle").build_synthetic_bundle
    bundle: Any = importlib.import_module("signora.bundle")
    build(tmp_path / "bundle", classes=4)
    rng = np.random.default_rng(5)
    parts: list[KeypointArrays] = []
    gaps: list[int] = []
    for index, label in enumerate((0, 1, 1, 2, 3)):
        word = synthetic.make_sequence(label, rng)
        parts += [word, freeze(word, 25)]
        gaps += [33, 900 if index == 2 else 33]
    parts.append(synthetic.make_sequence(0, rng))
    gaps.append(0)
    return Case(
        segmentation.PauseSegmenter, bundle.load_bundle(tmp_path / "bundle"), concat(parts, gaps)
    )


def freeze(word: KeypointArrays, frames: int) -> KeypointArrays:
    """Giữ yên tư thế cuối: khoảng nghỉ rõ ràng."""
    return KeypointArrays(
        np.repeat(word.points[-1:], frames, axis=0),
        np.repeat(word.mask[-1:], frames, axis=0),
        np.arange(frames, dtype=np.int64) * 33,
        word.width,
        word.height,
    )


def assert_same(actual: Replay, expected: Replay) -> None:
    assert actual.outcomes == expected.outcomes
    np.testing.assert_allclose(actual.scores, expected.scores, atol=SCORE_TOLERANCE, rtol=0)


def assert_same_tensors(seen: list[KeypointArrays], segments: list[Segment]) -> None:
    assert len(seen) == len(segments)
    for got, segment in zip(seen, segments, strict=True):
        want = segment.sequence
        assert got.points.dtype == np.float32 and got.points.tobytes() == want.points.tobytes()
        assert (got.mask == want.mask).all() and (got.t_ms == want.t_ms).all()
        assert (got.width, got.height) == (want.width, want.height)


@pytest.mark.parametrize("build", [fake_case, real_case])
def test_offline_rest_and_ws_agree(build: Callable[[Path], Case], tmp_path: Path) -> None:
    case = build(tmp_path)
    segments = offline_segments(case.factory, case.recognizer, case.arrays)
    expected = offline_replay(case.recognizer, segments)
    assert len(segments) >= 5, "fixture phải có nhiều đoạn"
    assert len({o.t_start_ms for o in expected.outcomes}) == len(segments)

    recorder = Recorder(case.recognizer)
    app = create_app(Settings(), recorder, segmenter_factory=case.factory)
    extractor = case.recognizer.manifest.extractor_version
    with serve(app) as address:
        recorder.seen.clear()
        assert_same(rest_replay(address, extractor, segments), expected)
        assert_same_tensors(recorder.seen, segments)
        for chunk in (1, 7, 30):
            recorder.seen.clear()
            assert_same(ws_replay(address, extractor, case.arrays, chunk), expected)
            assert_same_tensors(recorder.seen, segments)


def test_fake_fixture_covers_the_hard_cases() -> None:
    case = fake_case(Path())
    segments = offline_segments(case.factory, case.recognizer, case.arrays)
    outcomes = offline_replay(case.recognizer, segments).outcomes
    assert {o.status for o in outcomes} == {"accepted", "uncertain", "invalid_input"}
    assert outcomes[1].label_id == outcomes[2].label_id == 1  # từ lặp có ngắt
    assert not case.arrays.mask.all() and (np.diff(case.arrays.t_ms) > 400).any()
    assert case.arrays.mask[-1, LEFT_HAND_SLICE].any()
    assert case.arrays.points.shape[1] == NUM_POINTS


class ChunkSensitive(FakeSegmenter):
    """Segmenter sai cố ý: chốt đoạn ở cuối mỗi chunk."""

    def push(self, chunk: KeypointArrays) -> list[Segment]:
        return super().push(chunk) + self.flush()


def test_harness_catches_chunk_dependent_segmenter() -> None:
    case = fake_case(Path())
    segments = offline_segments(ChunkSensitive, case.recognizer, case.arrays)
    expected = offline_replay(case.recognizer, segments)
    app = create_app(Settings(), case.recognizer, segmenter_factory=ChunkSensitive)
    extractor = case.recognizer.manifest.extractor_version
    with serve(app) as address, pytest.raises(AssertionError):
        assert_same(ws_replay(address, extractor, case.arrays, 7), expected)
