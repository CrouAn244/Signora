"""Đo thời gian và VRAM trên dữ liệu tổng hợp cỡ SI447 để dự báo cả ma trận.

python -m ml.train.benchmark [--epochs 3] [--device cuda]

Không đọc dữ liệu thật và không lưu mô hình. Dự báo mạng lấy trần max_epochs của ngân sách.
"""

import argparse
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ml.train.clips import build_clip_set
from ml.train.config import NETWORK_KINDS, load_config
from ml.train.network import fit_network
from ml.train.svm import SvmGrid, fit_svm
from ml.train.synthetic import make_sequence

# Cỡ hai vocab evaluation: lớp, clip train, clip val.
SIZES = {"evaluation-subset": (94, 859, 319), "evaluation-447": (447, 2344, 1021)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    config = load_config()
    features = (config.features("svm"), config.features(NETWORK_KINDS[0]))
    total = 0.0
    for vocabulary, (classes, *counts) in SIZES.items():
        rng = np.random.default_rng(0)
        started = time.perf_counter()
        (svm_train, train), (svm_val, val) = (
            build_clip_set(
                ((make_sequence(i % classes, rng), i % classes) for i in range(n)), features
            )
            for n in counts
        )
        print(f"{vocabulary}: sinh và chuẩn hoá {time.perf_counter() - started:.0f} s", flush=True)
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
        total += fit.seconds
        print(f"  svm: {fit.seconds:.0f} s cho {len(fit.trials)} cấu hình", flush=True)
        for kind in NETWORK_KINDS:
            with tempfile.TemporaryDirectory() as folder:
                run = fit_network(
                    kind,
                    train,
                    val,
                    classes,
                    features=config.features(kind),
                    network_config=config.networks[kind],
                    budget=config.budget.model_copy(update={"patience": args.epochs + 1}),
                    augmentation=config.augment,
                    seed=0,
                    device=args.device,
                    checkpoint=Path(folder) / "c.pt",
                    fingerprint="benchmark",
                    stop_epoch=args.epochs,
                )
            per_epoch = run.seconds / run.epochs
            ceiling = per_epoch * config.budget.max_epochs * len(config.seeds)
            total += ceiling
            print(
                f"  {kind}: {per_epoch:.2f} s/epoch, VRAM {run.peak_vram_mb or 0:.0f} MB, "
                f"{run.parameters} tham số, trần {len(config.seeds)} seed {ceiling / 60:.0f} phút",
                flush=True,
            )
    print(f"Trần toàn ma trận evaluation: {total / 3600:.1f} giờ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
