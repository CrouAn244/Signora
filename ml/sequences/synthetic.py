"""Chuỗi ghép từ keypoint tổng hợp, để chạy thử tune/evaluate khi chưa có cổng SN-003."""

from dataclasses import asdict

import numpy as np

from ml.sequences.compose import Example, compose
from ml.sequences.manifest import LEAD_MS, PAUSE_MS, Item, SequenceSpec
from ml.train.clips import SyntheticSource
from ml.train.config import digest
from ml.train.synthetic import make_sequence
from signora.contracts.bundle import Vocabulary
from signora.contracts.sequence import KeypointArrays

STREAMS = {"val": 12, "test": 14}  # tách khỏi các luồng số ngẫu nhiên của SyntheticSource


def synthetic_specs(
    source: SyntheticSource, vocabulary: Vocabulary, role: str, count: int = 20
) -> tuple[list[SequenceSpec], str]:
    """Danh sách chuỗi và hash của nó, tương ứng tệp jsonl của dữ liệu thật."""
    stream = STREAMS[role]
    rng = np.random.default_rng([stream, source.classes])
    specs = []
    for number in range(count):
        labels = rng.integers(source.classes, size=int(rng.integers(2, 5))).tolist()
        items = tuple(
            Item(f"{number}-{i}", "", label, f"tổng_hợp_{label}", "synthetic", 0, 0)
            for i, label in enumerate(labels)
        )
        gaps = rng.integers(*PAUSE_MS, len(items) - 1).tolist()
        name = f"synthetic.{role}.{number:04d}"
        pauses = (LEAD_MS, *gaps, PAUSE_MS[1])
        specs.append(SequenceSpec(name, vocabulary, role, stream, items, pauses))
    sha256 = digest([*source.hashes(vocabulary), *(asdict(spec) for spec in specs)])
    return specs, sha256


def synthetic_examples(
    source: SyntheticSource, vocabulary: Vocabulary, role: str, count: int = 20
) -> tuple[list[Example], str]:
    def load(item: Item) -> KeypointArrays:
        seed = [STREAMS[role], *map(int, item.video_id.split("-"))]
        return make_sequence(item.label_id, np.random.default_rng(seed), noise=source.noise)

    specs, sha256 = synthetic_specs(source, vocabulary, role, count)
    return [compose(spec, load) for spec in specs], sha256
