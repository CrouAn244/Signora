"""Tạo bundle SVM chạy được từ dữ liệu tổng hợp để API/app test tích hợp.

python -m ml.train.synthetic_bundle --out <thư mục mới> [--vocabulary app-demo] [--samples a.json]
--samples ghi danh sách {label_id, label_vi, sequence} với sequence là thân POST /v1/recognize.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import get_args

import numpy as np

from ml.train.svm import SvmGrid, fit_svm
from ml.train.synthetic import FPS, make_dataset, make_sequence
from signora.bundle import bundle_digest, write_bundle
from signora.contracts.bundle import (
    BundleManifest,
    Label,
    SegmentationConfig,
    Threshold,
    Vocabulary,
)
from signora.contracts.sequence import KeypointSequence, encode_frames
from signora.features import SVM_FRAMES, FeatureConfig, prepare, svm_features

# Trùng signora.keypoints; ghi ở đây để không kéo gói đó vào khi chỉ cần bundle giả lập.
EXTRACTOR_VERSION = "mediapipe-1.2.3-holistic-video-1"
ASSET_SHA256 = "e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8"
SUPPLEMENTAL = 2  # số nhãn cuối mang data_tier ít dữ liệu khi vocab là app-demo


def synthetic_labels(vocabulary: Vocabulary, classes: int) -> list[Label]:
    core = classes - SUPPLEMENTAL if vocabulary == "app-demo" else classes
    return [
        Label(
            label_id=i,
            source_label=f"tổng_hợp_{i}",
            label_vi=f"tổng hợp {i}",
            data_tier="core_si447" if i < core else "supplemental_low_data",
        )
        for i in range(classes)
    ]


def build_synthetic_bundle(
    out: Path, vocabulary: Vocabulary = "app-demo", classes: int = 8, seed: int = 0
) -> BundleManifest:
    config = FeatureConfig(frames=SVM_FRAMES)
    parts = []
    for part_seed, per_class in ((seed, 12), (seed + 1, 6)):
        sequences, labels = make_dataset(classes, per_class, part_seed)
        parts.append((np.stack([svm_features(prepare(s, config)) for s in sequences]), labels))
    (x_train, y_train), (x_val, y_val) = parts
    fit = fit_svm(
        x_train,
        y_train,
        x_val,
        y_val,
        np.ones(len(y_val), dtype=np.bool_),
        classes,
        SvmGrid(c=(10.0,), gamma_scale=(0.3,), pca_components=32),
        seed,
    )
    manifest = {
        "bundle_version": f"synthetic-{vocabulary}-{seed}",
        "model_role": "app_demo" if vocabulary == "app-demo" else "evaluation",
        "vocabulary": vocabulary,
        "vocabulary_version": f"synthetic-{classes}",
        "model_kind": "svm",
        "model_config_json": {**config.to_json(), **{f"svm.{k}": v for k, v in fit.chosen.items()}},
        "extractor_version": EXTRACTOR_VERSION,
        "extractor_asset_sha256": ASSET_SHA256,
        "training_manifest_hash": "synthetic",
        "labels": synthetic_labels(vocabulary, classes),
        "threshold": Threshold(
            accept_score=0.5,
            score_rule="margin",
            source="heuristic",
            note="Dữ liệu tổng hợp, chỉ để test tích hợp; không phải mô hình nhận diện thật",
        ),
        "segmentation": SegmentationConfig(),
        "seed": seed,
        "code_sha": "synthetic",
    }
    return write_bundle(out, manifest, fit.model.to_bytes())


def write_samples(path: Path, classes: int, seed: int = 0) -> None:
    rng = np.random.default_rng([seed, 99])
    samples = []
    for label in range(classes):
        arrays = make_sequence(label, rng)
        body = KeypointSequence(
            extractor_version=EXTRACTOR_VERSION,
            fps_nominal=FPS,
            width=arrays.width,
            height=arrays.height,
            frames=encode_frames(arrays),
        )
        samples.append(
            {
                "label_id": label,
                "label_vi": f"tổng hợp {label}",
                "sequence": body.model_dump(mode="json"),
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(samples, ensure_ascii=False), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vocabulary", choices=get_args(Vocabulary), default="app-demo")
    parser.add_argument("--classes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--samples", type=Path)
    args = parser.parse_args(argv)
    if args.classes <= SUPPLEMENTAL:
        parser.error(f"--classes phải lớn hơn {SUPPLEMENTAL}")
    manifest = build_synthetic_bundle(args.out, args.vocabulary, args.classes, args.seed)
    if args.samples:
        write_samples(args.samples, args.classes, args.seed)
    print(manifest.bundle_version, bundle_digest(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
