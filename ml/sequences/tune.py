"""Dò tham số phân đoạn, CHỈ trên validation. Không có tuỳ chọn đọc test.

Chạy sau khi cổng SN-003 mở và có cache val (xem docs/data/segmentation.md):
  python -m ml.sequences.tune --cache <keypoints> --vocabulary evaluation-subset --out <tệp.json>
Video tự quay: thêm --recordings, --videos, --model như ml.sequences.evaluate.
"""

import argparse
import json
from collections.abc import Iterator, Sequence
from itertools import product
from pathlib import Path
from typing import Any

from ml.sequences.compose import Example
from ml.sequences.evaluate import add_source_arguments, evaluate, load_examples
from signora.contracts.bundle import SegmentationConfig

START_SPEED = (0.4, 0.6, 0.8, 1.0)
STOP_RATIO = (0.35, 0.5, 0.7)
MIN_ACTIVE_MS = (200, 300, 450)
MIN_PAUSE_MS = (400, 500, 650, 800)


def grid() -> Iterator[SegmentationConfig]:
    for start, ratio, active, pause in product(
        START_SPEED, STOP_RATIO, MIN_ACTIVE_MS, MIN_PAUSE_MS
    ):
        yield SegmentationConfig(
            start_speed=start,
            stop_speed=round(start * ratio, 3),
            min_active_ms=active,
            min_pause_ms=pause,
            source="validation",
        )


def tune(examples: Sequence[Example]) -> list[dict[str, Any]]:
    """Mọi cấu hình, tốt nhất trước: F1 ranh giới, rồi ít thẻ sai, rồi chờ nghỉ ngắn hơn."""
    results = []
    for config in grid():
        scores = evaluate(examples, config)["segmentation"]
        results.append({"config": config.model_dump(), "segmentation": scores})

    def rank(result: dict[str, Any]) -> tuple[float, int, int]:
        scores = result["segmentation"]
        return (
            -(scores["boundary_f1"] or 0.0),
            scores["false_emissions"],
            result["config"]["min_pause_ms"],
        )

    return sorted(results, key=rank)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_source_arguments(parser)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.out.resolve()
    examples, source = load_examples(args, "val")
    results = tune(examples)
    best = results[0]
    report = source | {"examples": len(examples)} | best | {"grid": results}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"examples": len(examples)} | best, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
