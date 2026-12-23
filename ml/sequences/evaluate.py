"""Nạp ví dụ và chấm phân đoạn (và WER khi có bundle).

Chuỗi ghép từ clip VieSign:
  python -m ml.sequences.evaluate --cache <keypoints> --vocabulary app-demo --role val
Video tự quay (chỉ ranh giới):
  python -m ml.sequences.evaluate --recordings <mốc.csv> --videos <thư mục> --cache <thư mục>
      --model <holistic_landmarker.task> --role val
Thêm --synthetic (bỏ --cache) để chạy thử trên keypoint tổng hợp. Dữ liệu thật cần cổng SN-003.
Role test chỉ chạy sau freeze: --bundle phải là một bundle đã khoá, cấu hình lấy từ bundle đó, mỗi
lần chạy ghi một dòng vào test-access.jsonl như ml.eval.score_test.
"""

import argparse
import hashlib
import importlib
import json
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

from ml.data.guards import guard_selection, learning_data
from ml.data.manifests import Manifest, load_manifest
from ml.data.viesign import DataError, default_catalog
from ml.eval import freeze
from ml.sequences.annotations import read_annotations
from ml.sequences.compose import Example, Word, compose
from ml.sequences.manifest import (
    SEQUENCE_DIR,
    TOLERANCE_MS,
    Item,
    SequenceSpec,
    check_specs,
    load_specs,
)
from ml.sequences.metrics import SegmentationCounts, WordErrors, segmentation_counts, word_errors
from ml.sequences.synthetic import synthetic_examples
from ml.train.clips import DataSource, ManifestSource, SyntheticSource
from ml.train.gate import GATE_FILE, GateError, require_gate
from ml.train.run_all import DEFAULT_ROOT, SYNTHETIC_ROOT
from ml.train.runs import code_sha
from ml.train.segmentation import SegmentationError, read_choice
from signora.bundle import bundle_digest, load_bundle
from signora.contracts.bundle import SegmentationConfig, Vocabulary
from signora.contracts.interfaces import Recognizer, Segment
from signora.contracts.results import SegmentStatus
from signora.contracts.sequence import KeypointArrays
from signora.segmentation import PauseSegmenter


def segment_all(arrays: KeypointArrays, config: SegmentationConfig) -> list[Segment]:
    segmenter = PauseSegmenter(config, arrays.width, arrays.height)
    return segmenter.push(arrays) + segmenter.flush()


def evaluate(
    examples: Sequence[Example],
    config: SegmentationConfig,
    recognizer: Recognizer | None = None,
    tolerance_ms: int = TOLERANCE_MS,
) -> dict[str, Any]:
    counts, errors = SegmentationCounts(), WordErrors()
    for example in examples:
        segments = segment_all(example.arrays, config)
        spans = [(int(s.sequence.t_ms[0]), int(s.sequence.t_ms[-1])) for s in segments]
        t_ms = example.arrays.t_ms
        counts += segmentation_counts(example.words, spans, int(t_ms[-1] - t_ms[0]), tolerance_ms)
        if recognizer is not None:
            reference = [word.label_id for word in example.words]
            if None in reference:
                raise DataError("video tự quay không có nhãn ký hiệu: không báo WER")
            hypothesis: list[int | None] = []
            for segment in segments:
                prediction = recognizer.predict(segment.sequence)
                if prediction.status is SegmentStatus.ACCEPTED:
                    hypothesis.append(prediction.top_k[0].label_id)
                elif prediction.status is SegmentStatus.UNCERTAIN:
                    hypothesis.append(None)
            errors += word_errors([r for r in reference if r is not None], hypothesis)
    report: dict[str, Any] = {
        "examples": len(examples),
        "tolerance_ms": tolerance_ms,
        "segmentation": counts.report(),
    }
    if recognizer is not None:
        report["wer_synthetic"] = errors.report()
    return report


def _keypoints() -> Any:
    # Nạp muộn: gói này kéo theo MediaPipe/OpenCV, chỉ có ở máy chấm.
    return importlib.import_module("signora.keypoints")


def guard_specs(specs: Sequence[SequenceSpec], manifest: Manifest) -> None:
    """Clip trong chuỗi dùng để chọn tham số phải qua cùng chốt chặn với chọn checkpoint."""
    used = {item.video_id for spec in specs for item in spec.items}
    rows = [row for row in manifest.rows("val") if row.video_id in used]
    guard_selection(rows, manifest, learning_data(manifest).train)


def load_composed(
    vocabulary: Vocabulary,
    role: str,
    cache: Path,
    directory: Path = SEQUENCE_DIR,
    *,
    selection: bool = False,
) -> tuple[list[Example], str]:
    """cache là --out của scripts/extract_batch.py. selection: dùng để chọn tham số."""
    specs, digest = load_specs(directory / f"{vocabulary}.{role}.jsonl")
    manifest = load_manifest(vocabulary)
    check_specs(specs, manifest, role)
    if selection:
        guard_specs(specs, manifest)
    catalog, keypoints = default_catalog(), _keypoints()
    root = cache / keypoints.CACHE_SCHEMA

    def load(item: Item) -> KeypointArrays:
        partition = catalog[item.video_id].signer_partition
        path = root / partition / f"{item.video_id}.npz"
        arrays: KeypointArrays = keypoints.read_cache(path, item.sha256).arrays()
        return arrays

    return [compose(spec, load) for spec in specs], digest


def load_recordings(
    marks: Path, role: str, videos: Path, cache: Path, model: Path
) -> tuple[list[Example], str]:
    """Video tự quay; trích keypoint một lần rồi dùng lại từ cache."""
    marks, videos, cache = marks.resolve(), videos.resolve(), cache.resolve()
    annotations = [a for a in read_annotations(marks).values() if a.info.split == role]
    by_clip = {a.info.clip_id: a for a in annotations}
    if len(by_clip) != len(annotations):
        raise DataError("một clip có nhiều người gán: chọn một bản gán trước khi chấm")
    keypoints = _keypoints()
    model_bytes = keypoints.load_model(model.resolve())
    cache.mkdir(parents=True, exist_ok=True)
    os.chdir(cache.anchor)  # MediaPipe crash khi cwd có dấu tiếng Việt
    examples = []
    for clip_id, annotation in sorted(by_clip.items()):
        source = videos / clip_id
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        path = cache / f"{digest}.npz"
        if not path.exists():
            keypoints.write_cache(path, keypoints.extract_video(source, model_bytes), digest)
        words = tuple(Word(mark.start_ms, mark.end_ms) for mark in annotation.marks)
        examples.append(Example(clip_id, keypoints.read_cache(path, digest).arrays(), words))
    return examples, hashlib.sha256(marks.read_bytes()).hexdigest()


def add_source_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cache", type=Path, help="cache keypoint, ngoài Git")
    parser.add_argument("--synthetic", action="store_true", help="keypoint tổng hợp, để chạy thử")
    parser.add_argument("--vocabulary", choices=get_args(Vocabulary), default="evaluation-subset")
    parser.add_argument("--recordings", type=Path, help="CSV mốc nghỉ của video tự quay")
    parser.add_argument("--videos", type=Path, help="thư mục video tự quay")
    parser.add_argument("--model", type=Path, help="holistic_landmarker.task")


def open_source(
    parser: argparse.ArgumentParser, args: argparse.Namespace, gate: Path
) -> DataSource:
    """Nguồn dữ liệu đã qua cổng SN-003; dữ liệu thật thiếu chữ ký thì dừng, chưa đọc gì."""
    if args.synthetic:
        if args.recordings:
            parser.error("--synthetic không đi cùng --recordings")
        return SyntheticSource()
    if args.cache is None:
        parser.error("cần --cache, hoặc --synthetic để chạy thử")
    source = ManifestSource(args.cache)
    try:
        require_gate(source, [args.vocabulary], gate)
    except GateError as error:
        parser.exit(2, f"{error}\n")
    return source


def load_examples(
    args: argparse.Namespace, source: DataSource, role: str, *, selection: bool = False
) -> tuple[list[Example], dict[str, Any]]:
    """Ví dụ và nguồn gốc của chúng, cùng tên trường với SegmentationChoice."""
    if args.recordings:
        if not (args.videos and args.model):
            raise SystemExit("--recordings cần --videos và --model")
        examples, digest = load_recordings(
            args.recordings, role, args.videos, args.cache, args.model
        )
    elif isinstance(source, SyntheticSource):
        examples, digest = synthetic_examples(source, args.vocabulary, role)
    else:
        examples, digest = load_composed(args.vocabulary, role, args.cache, selection=selection)
    if not examples:
        raise SystemExit(f"không có ví dụ nào ở role {role}")
    return examples, {
        "vocabulary": args.vocabulary,
        "data_kind": source.kind,
        "examples_source": "self_recorded" if args.recordings else "composed",
        "role": role,
        "manifest_sha256": source.hashes(args.vocabulary)[0],
        "examples_sha256": digest,
        "examples": len(examples),
    }


def open_test(args: argparse.Namespace, source: DataSource, root: Path) -> None:
    """Chỉ cho đọc test khi bundle đã freeze; ghi lần đọc trước khi mở dữ liệu."""
    if args.config or not args.bundle:
        raise freeze.FreezeError("role test cần --bundle đã freeze và không nhận --config")
    frozen = freeze.load_freeze(root, source)
    digest = bundle_digest(args.bundle)
    runs = [run for run in frozen["runs"] if run["bundle_digest"] == digest]
    if not runs:
        raise freeze.FreezeError(f"{args.bundle} không nằm trong danh sách đã freeze")
    entry = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "freeze_id": frozen["freeze_id"],
        "code_sha": code_sha(),
        "command": "ml.sequences.evaluate",
        "bundle": runs[0]["run"],
        "examples": "self_recorded" if args.recordings else "composed",
    }
    with (root / "test-access.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(entry, ensure_ascii=False) + "\n")


def main(argv: Sequence[str] | None = None, gate: Path = GATE_FILE) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_source_arguments(parser)
    parser.add_argument("--role", choices=("val", "test"), required=True)
    parser.add_argument("--config", type=Path, help="JSON từ ml.sequences.tune; bỏ trống: mặc định")
    parser.add_argument("--bundle", type=Path, help="gói suy luận: cấu hình, và WER chuỗi ghép")
    parser.add_argument("--runs-root", type=Path, help="thư mục đã freeze, chỉ dùng cho role test")
    args = parser.parse_args(argv)
    source = open_source(parser, args, gate)

    recognizer = None
    config = SegmentationConfig()
    if args.bundle:
        recognizer = load_bundle(args.bundle)
        config = recognizer.manifest.segmentation
        if recognizer.manifest.vocabulary != args.vocabulary:
            raise SystemExit("bundle khác vocabulary của chuỗi")
    try:
        if args.role == "test":
            root = args.runs_root or (SYNTHETIC_ROOT if args.synthetic else DEFAULT_ROOT)
            open_test(args, source, root)
        elif args.config:
            config = read_choice(args.config, args.vocabulary, source.kind).config
    except freeze.FreezeError as error:
        parser.exit(2, f"{error}\n")
    except SegmentationError as error:
        raise SystemExit(str(error)) from error
    examples, info = load_examples(args, source, args.role)
    if args.recordings:  # không có nhãn ký hiệu nên chỉ chấm ranh giới
        recognizer = None
    report = info | {"config": config.model_dump()} | evaluate(examples, config, recognizer)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
