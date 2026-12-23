"""Tab "Một từ" gửi REST cả đoạn có tay nghỉ; kết quả phải như clip sát ký hiệu và như WS."""

from pathlib import Path

import numpy as np
import pytest

from ml.train.synthetic import make_sequence
from ml.train.synthetic_bundle import build_synthetic_bundle
from services.api.app import create_app
from services.api.settings import Settings
from signora.bundle import load_bundle
from signora.contracts.codec import LEFT_HAND_SLICE, NUM_POINTS, RIGHT_HAND_SLICE
from signora.contracts.interfaces import Segment
from signora.contracts.sequence import KeypointArrays
from signora.features import SVM_FRAMES, FeatureConfig, prepare
from signora.segmentation import PauseSegmenter
from tests.api.support import serve
from tests.parity.harness import offline_replay, rest_replay, ws_replay
from tests.parity.test_stream_parity import assert_same, concat

pytest.importorskip("sklearn")
CLASSES = 6


def resting(word: KeypointArrays, at: int, frames: int, rng: np.random.Generator) -> KeypointArrays:
    """Tay nghỉ trước bụng (thấp hơn vai 1,3 lần bề rộng vai) nhưng vẫn thấy, nối tới frame at."""
    size = np.array([word.width, word.height])
    pose = word.points[at, :, :2] * size
    shoulder = float(np.hypot(*(pose[11] - pose[12])))
    pixels = np.repeat(pose[None], frames, axis=0)
    away = np.minimum(np.arange(frames) / 8, 1)[:, None, None]  # khoảng 260 ms đưa tay
    if at == 0:
        away = away[::-1]
    for wrist, part, side in ((15, LEFT_HAND_SLICE, 0.3), (16, RIGHT_HAND_SLICE, -0.3)):
        target = (pose[11] + pose[12]) / 2 + np.array([side, 1.3]) * shoulder
        for index in ([wrist], list(range(part.start, part.stop))):
            pixels[:, index] += away * (target - pose[index[0]])
    pixels += rng.normal(0, 0.01 * shoulder, pixels.shape)
    mask = np.repeat(word.mask[at][None], frames, axis=0)
    points = np.zeros((frames, NUM_POINTS, 3), dtype=np.float32)
    points[..., :2] = np.where(mask[..., None], pixels / size, 0)
    return KeypointArrays(points, mask, np.arange(frames) * 33, word.width, word.height)


def test_rest_word_with_resting_hands_matches_tight_clip_and_stream(tmp_path: Path) -> None:
    build_synthetic_bundle(tmp_path / "bundle", classes=CLASSES)
    recognizer = load_bundle(tmp_path / "bundle")
    rng = np.random.default_rng(3)
    tight = [make_sequence(label % CLASSES, rng, noise=0.005) for label in range(2 * CLASSES)]
    padded = [
        concat([resting(w, 0, 45, rng), w, resting(w, -1, 45, rng)], [33, 33, 0]) for w in tight
    ]
    features = FeatureConfig(frames=SVM_FRAMES)
    for word, long in zip(tight, padded, strict=True):
        spans = [prepare(x, features).dt_s * (SVM_FRAMES - 1) for x in (word, long)]
        # Gửi 3 s nghỉ; chỉ còn động tác đưa tay và phần giữ tay sát ký hiệu.
        assert spans[1] - spans[0] < 1.3
    segments = [Segment(i, word, int(word.t_ms[-1])) for i, word in enumerate(padded)]
    expected = [recognizer.predict(word, 1).top_k[0].label_id for word in tight]

    app = create_app(Settings(), recognizer, segmenter_factory=PauseSegmenter)
    extractor = recognizer.manifest.extractor_version
    with serve(app) as address:
        rest = rest_replay(address, extractor, segments)
        assert_same(rest, offline_replay(recognizer, segments))
        assert [o.top_labels[0] for o in rest.outcomes] == expected
        streamed = [
            [o.top_labels[0] for o in ws_replay(address, extractor, word, 7).outcomes]
            for word in padded[:CLASSES]
        ]
    # Lớp tổng hợp gần như đứng yên có thể bị bộ phân đoạn tách ở giữa hoặc bỏ qua.
    pairs = [(got, label) for got, label in zip(streamed, expected, strict=False) if got]
    assert len(pairs) >= 4 and all(set(got) == {label} for got, label in pairs)
