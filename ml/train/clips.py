"""Tập clip đã qua signora.features, và hai nguồn dữ liệu: manifest thật, tổng hợp."""

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from ml.train.config import digest
from ml.train.synthetic import make_sequence
from ml.train.synthetic_bundle import ASSET_SHA256, EXTRACTOR_VERSION, synthetic_labels
from signora.contracts.bundle import Label, Vocabulary
from signora.contracts.codec import BoolArray, FloatArray
from signora.contracts.sequence import KeypointArrays
from signora.features import FeatureConfig, InvalidSequence, Prepared, prepare, svm_features

IntArray = NDArray[np.int64]
UNKNOWN_LABEL = -1


@dataclass(frozen=True, slots=True)
class ClipSet:
    """Mảng chỉ chứa clip hợp lệ; labels và valid phủ mọi clip để giữ đúng mẫu số."""

    points: FloatArray  # [M, F, 67, 3]
    mask: BoolArray  # [M, F, 67]
    dt_s: NDArray[np.float32]  # [M]
    labels: IntArray  # [N]
    valid: BoolArray  # [N], đúng M phần tử True
    invalid_reasons: dict[str, int]

    @property
    def valid_labels(self) -> IntArray:
        return self.labels[self.valid]

    def prepared(self, index: int) -> Prepared:
        return Prepared(self.points[index], self.mask[index], float(self.dt_s[index]))

    def svm_matrix(self) -> FloatArray:
        """[M, D] đặc trưng SVM."""
        if len(self.points) == 0:
            raise ValueError("không có clip hợp lệ")
        return np.stack([svm_features(self.prepared(i)) for i in range(len(self.points))])


def build_clip_set(
    items: Iterable[tuple[KeypointArrays, int]], configs: Sequence[FeatureConfig]
) -> list[ClipSet]:
    """Một lượt đọc sinh ClipSet cho từng cấu hình (SVM 32 mẫu, mạng 64 mẫu)."""
    ready: list[list[Prepared]] = [[] for _ in configs]
    valid: list[list[bool]] = [[] for _ in configs]
    reasons: list[Counter[str]] = [Counter() for _ in configs]
    labels: list[int] = []
    for sequence, label in items:
        labels.append(label)
        for i, config in enumerate(configs):
            try:
                ready[i].append(prepare(sequence, config))
                valid[i].append(True)
            except InvalidSequence as error:
                valid[i].append(False)
                reasons[i][error.code] += 1
    result = []
    for config, clips, flags, why in zip(configs, ready, valid, reasons, strict=True):
        shape = (len(clips), config.frames, 67)
        points, mask = np.zeros((*shape, 3), np.float32), np.zeros(shape, np.bool_)
        for n, clip in enumerate(clips):
            points[n], mask[n] = clip.points, clip.mask
        result.append(
            ClipSet(
                points,
                mask,
                np.array([clip.dt_s for clip in clips], dtype=np.float32),
                np.array(labels, dtype=np.int64),
                np.array(flags, dtype=np.bool_),
                dict(why),
            )
        )
    return result


@dataclass(frozen=True, slots=True)
class SplitSets:
    svm: ClipSet
    network: ClipSet

    def of(self, kind: str) -> ClipSet:
        return self.svm if kind == "svm" else self.network


@dataclass(frozen=True, slots=True)
class LearningSets:
    """Dữ liệu học và chọn tham số của một vocab; không bao giờ chứa clip test."""

    vocabulary: Vocabulary
    vocabulary_version: str
    manifest_sha256: str
    unknown_sha256: str
    extractor_version: str
    extractor_asset_sha256: str
    labels: tuple[Label, ...]
    train: SplitSets
    val: SplitSets
    unknown_val: SplitSets
    # Chỉ app-demo: train + app-dev thuộc SI447-train, và phần app-dev còn độc lập với nó.
    refit: SplitSets | None = None
    refit_val: SplitSets | None = None
    signers: dict[str, int] = field(default_factory=dict)  # số người mỗi phần


@dataclass(frozen=True, slots=True)
class TestClip:
    __test__ = False  # không phải lớp test của pytest

    sequence: KeypointArrays
    label_id: int | None  # None: ngoài vocab
    signer: str


@dataclass(frozen=True, slots=True)
class TestClips:
    __test__ = False

    vocabulary: Vocabulary
    manifest_sha256: str
    unknown_sha256: str
    known: list[TestClip]
    unknown: list[TestClip]


class DataSource(Protocol):
    @property
    def kind(self) -> str: ...  # "viesign" hoặc "synthetic"

    def hashes(self, vocabulary: Vocabulary) -> tuple[str, str]: ...

    def check(self, vocabulary: Vocabulary) -> None:
        """Raise khi dữ liệu học của vocab chưa đủ để chạy; nhanh hơn nhiều so với learning()."""
        ...

    def learning(self, vocabulary: Vocabulary, features: Sequence[FeatureConfig]) -> LearningSets:
        """features: cấu hình SVM rồi cấu hình mạng."""
        ...

    def test(self, vocabulary: Vocabulary) -> TestClips: ...


class ManifestSource:
    """Manifest canonical (ml.data) + cache keypoint. Clip thiếu cache là lỗi, không bỏ qua."""

    kind = "viesign"

    def __init__(self, cache_root: Path, manifest_dir: Path | None = None, catalog: Any = None):
        from ml.data.manifests import MANIFEST_DIR  # type: ignore

        self._cache = cache_root
        self._manifests = manifest_dir or MANIFEST_DIR
        self._catalog = catalog  # None: danh mục canonical đã commit

    def _load(self, vocabulary: Vocabulary) -> Any:
        from ml.data.manifests import load_manifest  # type: ignore

        return load_manifest(vocabulary, self._manifests)

    def hashes(self, vocabulary: Vocabulary) -> tuple[str, str]:
        manifest = self._load(vocabulary)
        return manifest.sha256, manifest.unknown_sha256

    def _path(self, row: Any) -> Path:
        from signora.keypoints import CACHE_SCHEMA  # type: ignore

        return self._cache / str(CACHE_SCHEMA) / str(row.partition) / f"{row.video_id}.npz"

    def _require_cache(self, rows: Sequence[Any]) -> None:
        missing = sum(not self._path(row).is_file() for row in rows)
        if missing:
            raise FileNotFoundError(
                f"thiếu cache keypoint của {missing}/{len(rows)} clip trong {self._cache}"
            )

    def _read(self, row: Any) -> KeypointArrays:
        from signora.keypoints import read_cache  # type: ignore

        arrays: KeypointArrays = read_cache(self._path(row), row.sha256).arrays()
        return arrays

    def _split(self, rows: Sequence[Any], features: Sequence[FeatureConfig]) -> SplitSets:
        items = (
            (self._read(row), UNKNOWN_LABEL if row.label_id is None else row.label_id)
            for row in rows
        )
        return SplitSets(*build_clip_set(items, features))

    def _parts(self, manifest: Any) -> dict[str, Any]:
        """Dòng manifest của từng phần học và chọn tham số, đã qua chốt chặn rò rỉ."""
        from ml.data.guards import guard_selection, learning_data, refit_rows  # type: ignore

        data = learning_data(manifest, self._catalog)
        parts = {"train": data.train, "val": data.val, "unknown_val": data.unknown_val}
        if manifest.vocabulary == "app-demo":
            parts["refit"] = refit_rows(manifest, self._catalog)
            used = {row.video_id for row in parts["refit"]}
            parts["refit_val"] = [row for row in data.val if row.video_id not in used]
            guard_selection(
                parts["refit_val"] + data.unknown_val, manifest, parts["refit"], self._catalog
            )
        return parts

    def check(self, vocabulary: Vocabulary) -> None:
        from signora.keypoints import read_cache_meta  # type: ignore

        parts = self._parts(self._load(vocabulary))
        rows = {row.video_id: row for part in parts.values() for row in part}
        self._require_cache(list(rows.values()))
        for row in rows.values():
            read_cache_meta(self._path(row), row.sha256)

    def learning(self, vocabulary: Vocabulary, features: Sequence[FeatureConfig]) -> LearningSets:
        from signora.keypoints import ASSET_SHA256 as ASSET  # type: ignore
        from signora.keypoints import EXTRACTOR_VERSION as EXTRACTOR  # type: ignore

        manifest = self._load(vocabulary)
        parts = self._parts(manifest)
        self._require_cache([row for rows in parts.values() for row in rows])
        sets = {name: self._split(rows, features) for name, rows in parts.items()}
        return LearningSets(
            vocabulary=vocabulary,
            vocabulary_version=manifest.vocabulary_version,
            manifest_sha256=manifest.sha256,
            unknown_sha256=manifest.unknown_sha256,
            extractor_version=EXTRACTOR,
            extractor_asset_sha256=ASSET,
            labels=manifest.labels,
            signers={name: len({row.signer for row in rows}) for name, rows in parts.items()},
            **sets,
        )

    def test(self, vocabulary: Vocabulary) -> TestClips:
        manifest = self._load(vocabulary)
        known, unknown = manifest.rows("test"), manifest.rows("unknown_test")
        if any(row.partition != "test" for row in known + unknown):
            raise ValueError("tập test có clip không thuộc signer SI447-test")
        self._require_cache(known + unknown)
        return TestClips(
            vocabulary,
            manifest.sha256,
            manifest.unknown_sha256,
            [TestClip(self._read(row), row.label_id, row.signer) for row in known],
            [TestClip(self._read(row), None, row.signer) for row in unknown],
        )


@dataclass(frozen=True, slots=True)
class SyntheticSource:
    """Dữ liệu tổng hợp để kiểm mã và đo thời gian. Số đo không phải kết quả nhận diện."""

    classes: int = 8
    train_per_class: int = 8
    eval_per_class: int = 3
    unknown_classes: int = 6
    noise: float = 0.02

    @property
    def kind(self) -> str:
        return "synthetic"

    def hashes(self, vocabulary: Vocabulary) -> tuple[str, str]:
        sizes = [self.classes, self.train_per_class, self.eval_per_class, self.unknown_classes]
        value = digest([vocabulary, *sizes, self.noise])
        return value, digest([value, "unknown"])

    def check(self, vocabulary: Vocabulary) -> None:
        """Dữ liệu sinh tại chỗ nên luôn đủ."""

    def _items(
        self, stream: int, per_class: int, first: int = 0, known: bool = True
    ) -> list[tuple[KeypointArrays, int]]:
        rng = np.random.default_rng([stream, self.classes])
        count = self.classes if known else self.unknown_classes
        return [
            (make_sequence(first + c, rng, noise=self.noise), c if known else UNKNOWN_LABEL)
            for c in range(count)
            for _ in range(per_class)
        ]

    def learning(self, vocabulary: Vocabulary, features: Sequence[FeatureConfig]) -> LearningSets:
        def split(items: list[tuple[KeypointArrays, int]]) -> SplitSets:
            return SplitSets(*build_clip_set(items, features))

        manifest, unknown = self.hashes(vocabulary)
        train = self._items(1, self.train_per_class)
        val = self._items(2, self.eval_per_class)
        app = vocabulary == "app-demo"
        return LearningSets(
            vocabulary=vocabulary,
            vocabulary_version=f"synthetic-{self.classes}",
            manifest_sha256=manifest,
            unknown_sha256=unknown,
            extractor_version=EXTRACTOR_VERSION,
            extractor_asset_sha256=ASSET_SHA256,
            labels=tuple(synthetic_labels(vocabulary, self.classes)),
            train=split(train),
            val=split(val),
            unknown_val=split(self._items(3, self.eval_per_class, first=self.classes, known=False)),
            refit=split(train + val[::2]) if app else None,
            refit_val=split(val[1::2]) if app else None,
        )

    def test(self, vocabulary: Vocabulary) -> TestClips:
        manifest, unknown_hash = self.hashes(vocabulary)
        known = self._items(4, self.eval_per_class)
        if vocabulary == "app-demo":  # lớp cuối không có test, như bạn/muốn/ai ở app thật
            known = [item for item in known if item[1] != self.classes - 1]
        first = self.classes + self.unknown_classes
        unknown = self._items(5, self.eval_per_class, first=first, known=False)
        return TestClips(
            vocabulary,
            manifest,
            unknown_hash,
            [TestClip(s, label, f"s{i % 3}") for i, (s, label) in enumerate(known)],
            [TestClip(s, None, f"s{i % 3}") for i, (s, _) in enumerate(unknown)],
        )
