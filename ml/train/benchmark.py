"""Đo thời gian, VRAM, RAM trên dữ liệu tổng hợp cỡ dữ liệu thật để dự báo cả lịch chạy.

python -m ml.train.benchmark [--epochs 3] [--device cuda]

Lịch gồm đọc cache, hai baseline SVM, 18 run mạng, app-demo (hai lượt fit) và phần dự phòng chạy
lại. Không đọc dữ liệu thật và không lưu mô hình. Mạng tính trần max_epochs của ngân sách.
"""

import argparse
import tempfile
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from ml.train.clips import ClipSet, build_clip_set
from ml.train.config import NETWORK_KINDS, ExperimentConfig, load_config
from ml.train.memory import PeakRam
from ml.train.network import NetworkFit, fit_network
from ml.train.svm import SvmGrid, fit_svm
from ml.train.synthetic import make_sequence
from signora.contracts.sequence import KeypointArrays
from signora.features import FeatureConfig

# Lớp, clip train, clip val theo docs/data/manifests.md.
SIZES = {
    "evaluation-subset": (94, 859, 319),
    "evaluation-447": (447, 2344, 1021),
    "app-demo": (104, 847, 88),
}
APP_REFIT = 895  # app-train cộng 48 clip app-dev thuộc SI447-train
# Lượt đọc cache của ManifestSource.learning: train + val + unknown_val; app đọc thêm refit và
# phần dev còn lại.
CACHE_READS = {
    "evaluation-subset": 859 + 319 + 896,
    "evaluation-447": 2344 + 1021 + 896,
    "app-demo": 847 + 88 + 80 + APP_REFIT + 40,
}
CACHE_CLIPS, CACHE_FRAMES = 48, 126  # 126 frame: trung bình của mẫu 56 clip trong data-card.md


def _cache_seconds(features: Sequence[FeatureConfig]) -> float:
    """Giây mỗi clip cho kiểm khoá, đọc npz và chuẩn hoá, trên cache tổng hợp cùng cỡ tệp thật."""
    from signora.keypoints.cache import read_cache, read_cache_meta, write_cache
    from signora.keypoints.landmarks import RAW_SHAPES
    from signora.keypoints.video import ExtractedVideo

    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as folder:
        paths = [Path(folder) / f"{i}.npz" for i in range(CACHE_CLIPS)]
        for i, path in enumerate(paths):
            clip = make_sequence(i, rng)
            take = np.minimum(np.arange(CACHE_FRAMES), len(clip) - 1)
            t_ms = np.arange(CACHE_FRAMES, dtype=np.int64) * 33
            points = clip.points[take]
            raw = {
                name: rng.random((CACHE_FRAMES, *shape), dtype=np.float32)
                for name, shape in RAW_SHAPES.items()
            }
            raw["pose"][:, :25], raw["pose_visibility"][:] = points[:, :25], 1
            raw["left_hand"], raw["right_hand"] = points[:, 25:46], points[:, 46:]
            arrays = KeypointArrays(points, clip.mask[take], t_ms, clip.width, clip.height)
            write_cache(path, ExtractedVideo(arrays, 30.0, raw, "decoder", None), "0" * 64)
        size = sum(path.stat().st_size for path in paths) / len(paths) / 2**20

        def read() -> Iterator[tuple[KeypointArrays, int]]:
            for path in paths:
                read_cache_meta(path)
                yield read_cache(path).arrays(), 0

        started = time.perf_counter()
        ready = build_clip_set(read(), features)
        seconds = (time.perf_counter() - started) / len(paths)
    if not all(part.valid.all() for part in ready):
        raise RuntimeError("clip tổng hợp bị từ chối, số đo đọc cache không dùng được")
    print(
        f"cache: {seconds * 1000:.0f} ms/clip ({size:.2f} MB/clip, tệp vừa ghi nên còn trong RAM)"
    )
    return seconds


def _network(
    kind: str,
    train: ClipSet,
    val: ClipSet | None,
    classes: int,
    config: ExperimentConfig,
    device: str,
    epochs: int,
) -> NetworkFit:
    with tempfile.TemporaryDirectory() as folder:
        return fit_network(
            kind,
            train,
            val,
            classes,
            features=config.features(kind),
            network_config=config.networks[kind],
            budget=config.budget.model_copy(update={"patience": epochs + 1}),
            augmentation=config.augment,
            seed=0,
            device=device,
            checkpoint=Path(folder) / "c.pt",
            fingerprint="benchmark",
            stop_epoch=epochs,
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    config = load_config()
    features = (config.features("svm"), config.features(NETWORK_KINDS[0]))
    limit = config.budget.max_epochs
    per_clip = _cache_seconds(features)
    cache = {name: per_clip * reads for name, reads in CACHE_READS.items()}
    matrix, app, longest = 0.0, 0.0, 0.0
    warm = False
    with PeakRam() as ram:
        for vocabulary, (classes, train_clips, val_clips) in SIZES.items():
            is_app = vocabulary == "app-demo"
            rng = np.random.default_rng(0)
            sets = [
                build_clip_set(
                    ((make_sequence(i % classes, rng), i % classes) for i in range(n)), features
                )
                for n in (train_clips, val_clips, *([APP_REFIT] if is_app else []))
            ]
            (svm_train, train), (svm_val, val) = sets[:2]
            print(f"{vocabulary}: đọc cache {cache[vocabulary]:.0f} s", flush=True)
            grid = SvmGrid(config.svm.c, config.svm.gamma_scale, config.svm.pca_components)
            fit = fit_svm(
                svm_train.svm_matrix(),
                svm_train.valid_labels,
                svm_val.svm_matrix(),
                svm_val.labels,
                svm_val.valid,
                classes,
                grid,
                0,
            )
            print(f"  svm: {fit.seconds:.0f} s cho {len(fit.trials)} cấu hình", flush=True)
            matrix += 0 if is_app else fit.seconds
            for kind in NETWORK_KINDS:
                if not warm:  # khởi động CUDA không thuộc thời gian mỗi epoch
                    _network(kind, train, val, classes, config, args.device, 1)
                    warm = True
                run = _network(kind, train, val, classes, config, args.device, args.epochs)
                one = run.seconds / run.epochs * limit
                text = f"{run.seconds / run.epochs:.2f} s/epoch"
                if is_app:
                    refit = _network(
                        kind, sets[2][1], None, classes, config, args.device, args.epochs
                    )
                    one += refit.seconds / refit.epochs * limit
                    text += f", lượt cuối {refit.seconds / refit.epochs:.2f} s/epoch"
                    app = max(app, one)
                else:
                    matrix += one * len(config.seeds)
                longest = max(longest, one)
                print(
                    f"  {kind}: {text}, VRAM {run.peak_vram_mb or 0:.0f} MB, {run.parameters} "
                    f"tham số, trần {one / 60:.0f} phút/run",
                    flush=True,
                )
    reading = sum(cache.values())
    parts = {
        "đọc cache": reading,
        "ma trận evaluation": matrix,
        "app-demo, kiến trúc chậm nhất": app,
        "dự phòng chạy lại run dài nhất": longest,
    }
    for name, seconds in parts.items():
        print(f"{name}: {seconds / 60:.0f} phút")
    print(f"Trần cả lịch: {sum(parts.values()) / 3600:.1f} giờ; RAM đỉnh {ram.mb or 0:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
