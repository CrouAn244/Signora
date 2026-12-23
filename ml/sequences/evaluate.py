"""Nạp ví dụ và chấm phân đoạn (và WER khi có bundle).

Chuỗi tổng hợp:
  python -m ml.sequences.evaluate --cache <keypoints> --vocabulary app-demo --role val
Video tự quay (chỉ ranh giới):
  python -m ml.sequences.evaluate --recordings <mốc.csv> --videos <thư mục> --cache <thư mục>
      --model <holistic_landmarker.task> --role val
Role test chỉ chạy ở lần chấm cuối (SN-036), sau khi đã khoá cấu hình.
"""

import argparse
import hashlib
import importlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, get_args

from ml.data.manifests import load_manifest
from ml.data.viesign import DataError, default_catalog
from ml.sequences.annotations import read_annotations
from ml.sequences.compose import Example, Word, compose
from ml.sequences.manifest import SEQUENCE_DIR, Item, check_specs, load_specs
from ml.sequences.metrics import (
    TOLERANCE_MS,
    SegmentationCounts,
    WordErrors,
    segmentation_counts,
    word_errors,
)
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


def load_synthetic(
    vocabulary: Vocabulary, role: str, cache: Path, directory: Path = SEQUENCE_DIR
) -> tuple[list[Example], str]:
    """cache là --out của scripts/extract_batch.py."""
    specs, digest = load_specs(directory / f"{vocabulary}.{role}.jsonl")
    check_specs(specs, load_manifest(vocabulary), role)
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
    parser.add_argument("--cache", type=Path, required=True, help="cache keypoint, ngoài Git")
    parser.add_argument("--vocabulary", choices=get_args(Vocabulary), default="evaluation-subset")
    parser.add_argument("--recordings", type=Path, help="CSV mốc nghỉ của video tự quay")
    parser.add_argument("--videos", type=Path, help="thư mục video tự quay")
    parser.add_argument("--model", type=Path, help="holistic_landmarker.task")


def load_examples(args: argparse.Namespace, role: str) -> tuple[list[Example], dict[str, str]]:
    if args.recordings:
        if not (args.videos and args.model):
            raise SystemExit("--recordings cần --videos và --model")
        examples, digest = load_recordings(
            args.recordings, role, args.videos, args.cache, args.model
        )
        source = "self_recorded"
    else:
        examples, digest = load_synthetic(args.vocabulary, role, args.cache)
        source = f"synthetic/{args.vocabulary}"
    if not examples:
        raise SystemExit(f"không có ví dụ nào ở role {role}")
    return examples, {"source": source, "role": role, "manifest_sha256": digest}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_source_arguments(parser)
    parser.add_argument("--role", choices=("val", "test"), required=True)
    parser.add_argument("--config", type=Path, help="JSON từ ml.sequences.tune; bỏ trống: mặc định")
    parser.add_argument("--bundle", type=Path, help="gói suy luận để tính WER chuỗi tổng hợp")
    args = parser.parse_args(argv)

    recognizer: Recognizer | None = None
    config = SegmentationConfig()
    if args.bundle:
        recognizer = importlib.import_module("signora.bundle").load_bundle(args.bundle)
        assert recognizer is not None
        config = recognizer.manifest.segmentation
        if recognizer.manifest.vocabulary != args.vocabulary:
            raise SystemExit("bundle khác vocabulary của chuỗi")
    if args.config:
        text = args.config.read_text(encoding="utf-8")
        config = SegmentationConfig.model_validate(json.loads(text)["config"])
    examples, source = load_examples(args, args.role)
    report = source | {"config": config.model_dump()} | evaluate(examples, config, recognizer)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
