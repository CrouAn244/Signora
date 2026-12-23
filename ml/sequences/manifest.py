"""Manifest chuỗi tổng hợp: chỉ ghép clip cùng role của cùng một vocab.

Chạy: python -m ml.sequences.manifest [--check]
Tệp: manifests/sequences/<vocab>.<role>.jsonl, mỗi dòng một chuỗi; tất định theo SEED.
"""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from ml.data.manifests import MANIFEST_DIR, SEED, Manifest, ManifestRow, load_manifest
from ml.data.viesign import DataError
from signora.contracts.bundle import Vocabulary

SEQUENCE_DIR = MANIFEST_DIR / "sequences"
PUBLISHED: tuple[tuple[Vocabulary, str], ...] = (
    ("evaluation-subset", "val"),
    ("evaluation-subset", "test"),
    ("app-demo", "val"),
    ("app-demo", "test"),
)
COUNT = 60
WORDS = (2, 5)
PAUSE_MS = (700, 1500)
LEAD_MS = 600
REPEAT_RATE = 0.2
# Ca khó trong ký hiệu: giữ tĩnh và mất dấu tay, đều ngắn hơn khoảng nghỉ ngắn nhất.
HOLD_RATE, HOLD_MS = 0.15, (150, 350)
DROPOUT_RATE, DROPOUT_MS = 0.15, (60, 250)
# Lệch tối đa để một ranh giới được tính là khớp. Ghi vào từng chuỗi nên được khoá theo hash tệp.
TOLERANCE_MS = 300


@dataclass(frozen=True, slots=True)
class Item:
    video_id: str
    sha256: str
    label_id: int
    source_label: str
    signer: str
    hold_ms: int
    dropout_ms: int


@dataclass(frozen=True, slots=True)
class SequenceSpec:
    sequence_id: str
    vocabulary: str
    role: str
    seed: int
    items: tuple[Item, ...]
    pauses_ms: tuple[int, ...]  # trước từ đầu, giữa các từ, sau từ cuối
    tolerance_ms: int = TOLERANCE_MS

    def __post_init__(self) -> None:
        if len(self.pauses_ms) != len(self.items) + 1 or not self.items:
            raise DataError(f"{self.sequence_id}: số khoảng nghỉ không khớp số từ")


def generate(
    manifest: Manifest, role: str, count: int = COUNT, seed: int = SEED
) -> list[SequenceSpec]:
    if role not in ("train", "val", "test"):
        raise DataError(f"không ghép chuỗi từ role {role}")
    by_label: dict[int, list[ManifestRow]] = defaultdict(list)
    for row in manifest.rows(role):
        assert row.label_id is not None
        by_label[row.label_id].append(row)
    labels = sorted(by_label)
    if len(labels) < 2:
        raise DataError(f"{manifest.vocabulary}/{role}: cần ít nhất hai lớp")
    rng = random.Random(f"{seed}/{manifest.vocabulary}/{role}")

    def item(label: int, avoid: str | None) -> Item:
        # Từ lặp dùng clip khác khi lớp có nhiều clip.
        rows = [r for r in by_label[label] if r.video_id != avoid] or by_label[label]
        row = rng.choice(rows)
        hold = rng.randint(*HOLD_MS) if rng.random() < HOLD_RATE else 0
        dropout = rng.randint(*DROPOUT_MS) if rng.random() < DROPOUT_RATE else 0
        return Item(row.video_id, row.sha256, label, row.source_label, row.signer, hold, dropout)

    specs = []
    for number in range(count):
        items: list[Item] = []
        for _ in range(rng.randint(*WORDS)):
            last = items[-1] if items else None
            if last and rng.random() < REPEAT_RATE:
                items.append(item(last.label_id, last.video_id))
            else:
                others = [label for label in labels if last is None or label != last.label_id]
                items.append(item(rng.choice(others), None))
        gaps = [rng.randint(*PAUSE_MS) for _ in items[1:]]
        specs.append(
            SequenceSpec(
                f"{manifest.vocabulary}.{role}.{number:04d}",
                manifest.vocabulary,
                role,
                seed,
                tuple(items),
                (LEAD_MS, *gaps, PAUSE_MS[1]),
            )
        )
    return specs


def dump(specs: Sequence[SequenceSpec]) -> bytes:
    lines = [json.dumps(asdict(spec), ensure_ascii=False) + "\n" for spec in specs]
    return "".join(lines).encode("utf-8")


def load_specs(path: Path) -> tuple[list[SequenceSpec], str]:
    """Các chuỗi và SHA-256 của tệp."""
    data = path.read_bytes()
    specs = []
    for line in data.decode("utf-8").splitlines():
        raw = json.loads(line)
        raw["items"] = tuple(Item(**item) for item in raw["items"])
        raw["pauses_ms"] = tuple(raw["pauses_ms"])
        specs.append(SequenceSpec(**raw))
    return specs, hashlib.sha256(data).hexdigest()


def check_specs(specs: Sequence[SequenceSpec], manifest: Manifest, role: str) -> None:
    """Mọi clip phải thuộc đúng role của đúng vocab; gọi trước khi chọn tham số hoặc chấm."""
    allowed = {(r.video_id, r.sha256, r.label_id) for r in manifest.rows(role)}
    for spec in specs:
        if (spec.vocabulary, spec.role) != (manifest.vocabulary, role):
            raise DataError(f"{spec.sequence_id}: không thuộc {manifest.vocabulary}/{role}")
        if spec.tolerance_ms != TOLERANCE_MS:
            raise DataError(f"{spec.sequence_id}: dung sai khác {TOLERANCE_MS} ms của mã chấm")
        for item in spec.items:
            if (item.video_id, item.sha256, item.label_id) not in allowed:
                raise DataError(f"{spec.sequence_id}: {item.video_id} không thuộc role {role}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=SEQUENCE_DIR)
    parser.add_argument("--check", action="store_true", help="chỉ so với tệp đã có, không ghi")
    args = parser.parse_args(argv)
    stale = 0
    for vocabulary, role in PUBLISHED:
        specs = generate(load_manifest(vocabulary), role)
        data, path = dump(specs), args.out / f"{vocabulary}.{role}.jsonl"
        if args.check:
            fresh = path.is_file() and path.read_bytes() == data
            stale += not fresh
            print(path.name, "khớp" if fresh else "LỆCH")
            continue
        args.out.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        words = sum(len(spec.items) for spec in specs)
        print(path.name, f"{len(specs)} chuỗi, {words} từ", hashlib.sha256(data).hexdigest()[:12])
    return 1 if stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
