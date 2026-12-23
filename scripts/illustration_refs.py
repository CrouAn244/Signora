"""Chọn clip và xuất khung tham chiếu vào staging ngoài Git (SN-031).

  python -m scripts.illustration_refs build    chọn clip + 3-5 mốc cho mỗi từ chưa có bộ
  python -m scripts.illustration_refs status   đếm theo trạng thái

Chỉ dùng clip của signer SI447-train/val. Từ nào còn clip chưa có cache keypoint thì để lại, chạy
lại build sau khi scripts/extract_batch.py xong. Chỉ in số tổng hợp và tên từ, không in keypoint.
Duyệt khung: python -m scripts.illustration_frames
"""

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from ml.illustrations.refs import DEFAULT_CACHE, DEFAULT_ROOT, RefError, Workshop

REASONS = {
    "missing_cache": "chưa đủ cache keypoint",
    "no_source": "không có clip được phép",
    "no_clear_clip": "không clip nào chọn được mốc",
    "error": "lỗi khi xuất",
}


def build(shop: Workshop, limit: int | None = None) -> dict[str, list[int]]:
    """Trạng thái -> label_id. Từ đã có bộ (kể cả bị loại) không bị chọn lại."""
    done = shop.store.current()
    result: dict[str, list[int]] = {"ok": [], "exists": sorted(done)}
    for label_id in sorted(shop.labels):
        if label_id in done:
            continue
        if limit is not None and len(result["ok"]) >= limit:
            break
        try:
            state, _ = shop.build(label_id)
        except RefError as error:
            print(f"  {shop.labels[label_id].label_vi}: {error}")
            state = "error"
        result.setdefault(state, []).append(label_id)
    return result


def summary(shop: Workshop) -> dict[str, object]:
    sets = shop.store.current().values()
    steps = [len(item.steps) for item in sets]
    return {
        "labels": len(shop.labels),
        "sets": len(steps),
        "status": dict(Counter("approved" if s.is_approved else s.status for s in sets)),
        "images_expected": sum(steps),
        "steps_per_set": dict(sorted(Counter(steps).items())),
        "static": sum(item.static for item in sets),
        "with_warnings": sum(bool(item.warnings) for item in sets),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=("build", "status"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--video-root", type=Path)
    parser.add_argument("--limit", type=int, help="chỉ xuất tối đa chừng này từ")
    args = parser.parse_args(argv)
    shop = Workshop.open(args.root, args.cache, args.video_root)
    if args.command == "build":
        result = build(shop, args.limit)
        print(f"xuất mới {len(result.pop('ok'))} bộ, đã có sẵn {len(result.pop('exists'))}")
        for state, ids in sorted(result.items()):
            names = ", ".join(shop.labels[i].label_vi for i in ids)
            print(f"{REASONS[state]}: {len(ids)} từ ({names})")
    print(json.dumps(summary(shop), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
