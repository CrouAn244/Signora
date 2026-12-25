"""Sinh và nạp manifest từng vocab: evaluation-447, evaluation-subset, app-demo.

Chạy: python -m ml.data.manifests --data-root <VieSign10K/VieSign10K> [--check]
Cùng đầu vào và SEED luôn cho cùng byte. Mỗi vocab có ba tệp: <vocab>.csv (lớp đã biết),
<vocab>.unknown.csv (pool âm) và <vocab>.json (nhãn, quy tắc, số đếm, hash).
"""

import argparse
import csv
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import astuple, dataclass, fields
from pathlib import Path
from typing import Any, get_args

from ml.data.viesign import (
    ALL_ROWS_CSV,
    EXCLUDED,
    PARTITIONS,
    REPO,
    SI447_CSV,
    SIGNER_CSV,
    Catalog,
    Clip,
    DataError,
    display_label,
    load_catalog,
    verify_catalog,
)
from signora.contracts.bundle import Label, Vocabulary

SEED = 20261224
MANIFEST_DIR = REPO / "manifests"
VOCABULARIES: tuple[Vocabulary, ...] = get_args(Vocabulary)
ROLES = ("train", "val", "test")
UNKNOWN_ROLES = ("unknown_val", "unknown_test")

CORE = "core_si447"
SUPPLEMENTAL = "supplemental_low_data"
NEGATIVE = "unknown"

# D5: lọc lớp trên metadata, khoá trước huấn luyện.
SUBSET_MIN = {"train": 6, "val": 2, "test": 2}
# Clip học -> clip test mà An xem tay kết luận là cùng một lần quay (SN-003, 25/12/2026).
SAME_TAKE_AS_TEST = {"VTV2172": "VTV2168"}
# D6: nhãn nguồn của mười từ bổ sung, thứ tự này quyết định label_id 94..103.
SUPPLEMENTAL_LABELS = (
    "bạn",
    "muốn",
    "uống",
    "khỏe",
    "học",
    "nhà",
    "bệnh_viện",
    "đau",
    "chào",
    "ai",
)
# App-dev lấy cả người từ SI447-train, dừng khi lớp lõi còn quá ít để học.
DEV_MAX_FRACTION = 0.15
DEV_MIN_CLIPS_LEFT = 4
DEV_MIN_SIGNERS_LEFT = 2


@dataclass(frozen=True, slots=True)
class ManifestRow:
    video_id: str
    relative_path: str
    sha256: str
    source_label: str
    label_id: int | None  # None với pool âm
    signer: str
    partition: str  # partition SI447 của signer: train | val | test
    role: str
    data_tier: str
    source_csv: str
    source_column: str


@dataclass(frozen=True, slots=True)
class Manifest:
    vocabulary: Vocabulary
    labels: tuple[Label, ...]
    known: tuple[ManifestRow, ...]
    unknown: tuple[ManifestRow, ...]
    sha256: str  # của <vocab>.csv, dùng làm training_manifest_hash
    unknown_sha256: str
    vocabulary_version: str

    def rows(self, role: str) -> list[ManifestRow]:
        """Không kiểm rò rỉ. Đường học và chọn tham số dùng ml.data.guards.learning_data."""
        if role not in ROLES + UNKNOWN_ROLES:
            raise DataError(f"role không hợp lệ: {role}")
        return [row for row in self.known + self.unknown if row.role == role]


def _row(clip: Clip, label_id: int | None, role: str, tier: str) -> ManifestRow:
    return ManifestRow(
        clip.video_id,
        clip.relative_path,
        clip.sha256,
        clip.label,
        label_id,
        clip.signer,
        clip.signer_partition,
        role,
        tier,
        clip.source_csv,
        clip.source_column,
    )


def _ordered(rows: Iterable[ManifestRow]) -> list[ManifestRow]:
    order = {role: index for index, role in enumerate(ROLES + UNKNOWN_ROLES)}
    return sorted(rows, key=lambda row: (order[row.role], row.video_id))


def si447_labels(catalog: Catalog) -> list[str]:
    return sorted({c.label for c in catalog.values() if c.row_partition in PARTITIONS})


def subset_labels(catalog: Catalog) -> list[str]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for clip in catalog.values():
        if clip.row_partition in PARTITIONS:
            counts[clip.label][clip.row_partition] += 1
    return sorted(
        label
        for label, count in counts.items()
        if all(count[part] >= minimum for part, minimum in SUBSET_MIN.items())
    )


def evaluation_rows(catalog: Catalog, labels: Sequence[str]) -> list[ManifestRow]:
    ids = {label: index for index, label in enumerate(labels)}
    return _ordered(
        _row(clip, ids[clip.label], clip.row_partition, CORE)
        for clip in catalog.values()
        if clip.row_partition in PARTITIONS
        and clip.label in ids
        and clip.video_id not in SAME_TAKE_AS_TEST
    )


def split_shared_classes(catalog: Catalog, seed: int = SEED) -> tuple[list[str], list[str]]:
    """Chia lớp ngoài SI447 có mặt ở cả signer val và test thành hai nửa rời nhau.

    Chia một lần trên toàn bộ lớp giao, nên một lớp không đổi phía giữa các vocab.
    """
    seen: dict[str, set[str]] = {"val": set(), "test": set()}
    for clip in catalog.values():
        if clip.row_partition == EXCLUDED and clip.signer_partition in seen:
            seen[clip.signer_partition].add(clip.label)
    shared = sorted(seen["val"] & seen["test"])
    random.Random(seed).shuffle(shared)
    half = (len(shared) + 1) // 2
    return sorted(shared[:half]), sorted(shared[half:])


def unknown_rows(
    catalog: Catalog,
    known_labels: Iterable[str],
    blocked_signers: Iterable[str] = (),
    seed: int = SEED,
) -> list[ManifestRow]:
    """Pool âm từ lớp ngoài SI447. Lớp SI447 ngoài tập con không vào pool, vì checkpoint khởi
    tạo có thể đã học chúng."""
    known, blocked = set(known_labels), set(blocked_signers)
    val_side, test_side = map(set, split_shared_classes(catalog, seed))
    rows = []
    for clip in catalog.values():
        if clip.row_partition != EXCLUDED or clip.label in known or clip.signer in blocked:
            continue
        if clip.signer_partition == "val" and clip.label not in test_side:
            rows.append(_row(clip, None, "unknown_val", NEGATIVE))
        elif clip.signer_partition == "test" and clip.label not in val_side:
            rows.append(_row(clip, None, "unknown_test", NEGATIVE))
    return _ordered(rows)


def choose_dev_signers(
    core_train: Sequence[Clip], pinned: Iterable[str], seed: int = SEED
) -> list[str]:
    """Người SI447-train giữ làm app-dev. pinned là người có clip bổ sung, phải ở lại train."""
    held: list[str] = []
    candidates = sorted({clip.signer for clip in core_train} - set(pinned))
    random.Random(seed).shuffle(candidates)
    labels = {clip.label for clip in core_train}
    for signer in candidates:
        left = [c for c in core_train if c.signer not in {*held, signer}]
        clips = Counter(c.label for c in left)
        people = Counter(label for label, _ in {(c.label, c.signer) for c in left})
        if (
            len(core_train) - len(left) <= DEV_MAX_FRACTION * len(core_train)
            and all(clips[label] >= DEV_MIN_CLIPS_LEFT for label in labels)
            and all(people[label] >= DEV_MIN_SIGNERS_LEFT for label in labels)
        ):
            held.append(signer)
    return sorted(held)


@dataclass(frozen=True, slots=True)
class AppSelection:
    rows: list[ManifestRow]
    dropped: dict[str, list[str]]  # lý do -> ID clip bị bỏ
    dev_signers: list[str]


def app_rows(
    catalog: Catalog, core: Sequence[str], extra: Sequence[str], seed: int = SEED
) -> AppSelection:
    """Train: SI447-train lõi + clip bổ sung của signer train/val.

    Val (app-dev): người SI447-train giữ riêng + SI447-val lõi của người không có clip bổ sung.
    Test: SI447-test lõi + clip bổ sung của signer test. Train và val không giao signer; từ bổ
    sung không có app-dev vì mọi clip học được đều thuộc người đang ở train.
    """
    ids = {label: index for index, label in enumerate([*core, *extra])}
    core_set, extra_set = set(core), set(extra)
    in_core = [c for c in catalog.values() if c.row_partition in PARTITIONS and c.label in core_set]
    supplemental = [
        c
        for c in catalog.values()
        if c.row_partition == EXCLUDED and c.label in extra_set and c.signer_partition in PARTITIONS
    ]
    pinned = {c.signer for c in supplemental if c.signer_partition != "test"}
    dev = choose_dev_signers([c for c in in_core if c.row_partition == "train"], pinned, seed)

    dropped: dict[str, list[str]] = {"val_signer_in_train": [], "duplicate": [], "conflict": []}
    chosen: list[tuple[str, Clip]] = []
    for clip in in_core:
        if clip.row_partition == "val" and clip.signer in pinned:
            dropped["val_signer_in_train"].append(clip.video_id)
        elif clip.row_partition == "train" and clip.signer in dev:
            chosen.append(("val", clip))
        else:
            chosen.append((clip.row_partition, clip))
    chosen += [("test" if c.signer_partition == "test" else "train", c) for c in supplemental]

    labels_by_hash: dict[str, set[str]] = defaultdict(set)
    for clip in catalog.values():
        if clip.label:
            labels_by_hash[clip.sha256].add(clip.label)
    seen: set[str] = set()
    rows = []
    for role, clip in sorted(chosen, key=lambda item: item[1].video_id):
        if role != "test":
            if len(labels_by_hash[clip.sha256]) > 1:
                dropped["conflict"].append(clip.video_id)
                continue
            if role == "train" and clip.sha256 in seen:
                dropped["duplicate"].append(clip.video_id)
                continue
            seen.add(clip.sha256)
        tier = CORE if clip.label in core_set else SUPPLEMENTAL
        rows.append(_row(clip, ids[clip.label], role, tier))
    return AppSelection(_ordered(rows), {k: sorted(v) for k, v in dropped.items()}, dev)


# --- ghi và nạp ---------------------------------------------------------------------------

_COLUMNS = [field.name for field in fields(ManifestRow)]


def _csv_bytes(rows: Iterable[ManifestRow]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(_COLUMNS)
    writer.writerows(astuple(row) for row in rows)
    return buffer.getvalue().encode("utf-8")


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _counts(rows: Sequence[ManifestRow], roles: Iterable[str]) -> dict[str, dict[str, int]]:
    result = {}
    for role in roles:
        part = [row for row in rows if row.role == role]
        result[role] = {
            "clips": len(part),
            "classes": len({row.source_label for row in part}),
            "signers": len({row.signer for row in part}),
        }
    return result


def _label_table(core: Sequence[str], extra: Sequence[str] = ()) -> list[Label]:
    table = [
        Label.model_validate(
            {
                "label_id": index,
                "source_label": source,
                "label_vi": display_label(source),
                "data_tier": CORE if index < len(core) else SUPPLEMENTAL,
            }
        )
        for index, source in enumerate([*core, *extra])
    ]
    if len({label.label_vi for label in table}) != len(table):
        raise DataError("hai nhãn nguồn có cùng dạng hiển thị")
    return table


SAME_TAKE_RULE = f"bỏ clip val cùng lần quay với clip test: {', '.join(sorted(SAME_TAKE_AS_TEST))}"
RULES = {
    "evaluation-447": [
        "SI447 nguyên trạng, giữ cả cặp trùng byte trong cùng split",
        SAME_TAKE_RULE,
    ],
    "evaluation-subset": [
        f"lớp SI447 có train>={SUBSET_MIN['train']}, val>={SUBSET_MIN['val']}, "
        f"test>={SUBSET_MIN['test']} (đếm trên SI447 công bố); clip và split giữ nguyên SI447",
        SAME_TAKE_RULE,
    ],
    "app-demo": [
        "lõi = nhãn evaluation-subset cùng label_id; bổ sung = 10 từ D6",
        "train = SI447-train lõi + clip bổ sung của signer train/val",
        "val (app-dev) = signer SI447-train giữ riêng + SI447-val lõi của signer không ở train",
        "test = SI447-test lõi + clip bổ sung của signer test",
        f"signer giữ riêng: xáo theo seed, nhận khi tổng <= {DEV_MAX_FRACTION:.0%} train lõi, "
        f"mỗi lớp lõi còn >= {DEV_MIN_CLIPS_LEFT} clip và >= {DEV_MIN_SIGNERS_LEFT} signer",
        "train bỏ bản trùng byte; train/val bỏ cặp trùng byte khác nhãn",
        "refit sau khi chọn tham số chỉ được thêm app-dev có partition=train",
    ],
}
UNKNOWN_RULE = (
    "lớp ngoài SI447, bỏ lớp đã biết của vocab; signer val -> unknown_val, signer test -> "
    "unknown_test; lớp có ở cả hai phía chia đôi theo seed; app bỏ signer đã ở app-train"
)
RIGHTS = {
    "attribution": "VieSign-10K (Zenodo record 23610105); nguồn video gốc: YouTube và QIPEDC",
    "rights_status": "chưa xác minh từng clip, chỉ demo học tập local",
}


def build(catalog: Catalog, seed: int = SEED) -> dict[str, bytes]:
    """Tên tệp -> nội dung của cả ba vocab."""
    full, subset = si447_labels(catalog), subset_labels(catalog)
    app = app_rows(catalog, subset, SUPPLEMENTAL_LABELS, seed)
    val_side, test_side = split_shared_classes(catalog, seed)
    plans: dict[Vocabulary, tuple[list[Label], list[ManifestRow], set[str]]] = {
        "evaluation-447": (_label_table(full), evaluation_rows(catalog, full), set()),
        "evaluation-subset": (_label_table(subset), evaluation_rows(catalog, subset), set()),
        "app-demo": (
            _label_table(subset, SUPPLEMENTAL_LABELS),
            app.rows,
            {row.signer for row in app.rows if row.role == "train"},
        ),
    }
    files: dict[str, bytes] = {}
    for name, (labels, known, blocked) in plans.items():
        sources = {label.source_label for label in labels}
        unknown = unknown_rows(catalog, sources, blocked, seed)
        known_csv, unknown_csv = _csv_bytes(known), _csv_bytes(unknown)
        dumped = [label.model_dump() for label in labels]
        summary: dict[str, Any] = {
            "format": "signora-manifest-v1",
            "vocabulary": name,
            "vocabulary_version": f"{name}-{_sha256(_json_bytes(dumped))[:12]}",
            "seed": seed,
            "sha256": _sha256(known_csv),
            "unknown_sha256": _sha256(unknown_csv),
            "counts": _counts(known, ROLES) | _counts(unknown, UNKNOWN_ROLES),
            "rules": [*RULES[name], UNKNOWN_RULE],
            "unknown_shared_classes": {
                "unknown_val": [label for label in val_side if label not in sources],
                "unknown_test": [label for label in test_side if label not in sources],
            },
        }
        if name == "app-demo":
            summary["dev_signers_from_train"] = app.dev_signers
            summary["dropped"] = app.dropped
            summary["supplemental_coverage"] = {
                source: {
                    role: _coverage([r for r in known if r.role == role], source) for role in ROLES
                }
                for source in SUPPLEMENTAL_LABELS
            }
        files[f"{name}.csv"] = known_csv
        files[f"{name}.unknown.csv"] = unknown_csv
        files[f"{name}.json"] = _json_bytes(summary | RIGHTS | {"labels": dumped})
    return files


def _coverage(rows: Sequence[ManifestRow], source: str) -> dict[str, int]:
    part = [row for row in rows if row.source_label == source]
    return {"clips": len(part), "signers": len({row.signer for row in part})}


def _parse(data: bytes) -> tuple[ManifestRow, ...]:
    reader = csv.DictReader(io.StringIO(data.decode("utf-8")))
    if reader.fieldnames != _COLUMNS:
        raise DataError("manifest sai cột")
    rows = []
    for raw in reader:
        label_id = raw.pop("label_id")
        rows.append(ManifestRow(label_id=int(label_id) if label_id else None, **raw))
    return tuple(rows)


def load_manifest(vocabulary: Vocabulary, directory: Path = MANIFEST_DIR) -> Manifest:
    """Nạp manifest đã commit; sai hash, sai vocab hoặc nhãn lệch bảng nhãn là lỗi."""
    summary = json.loads((directory / f"{vocabulary}.json").read_text(encoding="utf-8"))
    known_csv = (directory / f"{vocabulary}.csv").read_bytes()
    unknown_csv = (directory / f"{vocabulary}.unknown.csv").read_bytes()
    if summary["vocabulary"] != vocabulary:
        raise DataError(f"{vocabulary}.json khai vocab {summary['vocabulary']}")
    if (_sha256(known_csv), _sha256(unknown_csv)) != (
        summary["sha256"],
        summary["unknown_sha256"],
    ):
        raise DataError(f"{vocabulary}: CSV không khớp hash trong JSON")
    labels = tuple(Label.model_validate(item) for item in summary["labels"])
    names = {label.label_id: label.source_label for label in labels}
    manifest = Manifest(
        vocabulary,
        labels,
        _parse(known_csv),
        _parse(unknown_csv),
        summary["sha256"],
        summary["unknown_sha256"],
        summary["vocabulary_version"],
    )
    for row in manifest.known:
        if row.label_id is None or names.get(row.label_id) != row.source_label:
            raise DataError(f"{row.video_id}: nhãn không khớp bảng nhãn")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=MANIFEST_DIR)
    parser.add_argument("--check", action="store_true", help="chỉ so với tệp đã có, không ghi")
    args = parser.parse_args(argv)

    catalog = load_catalog()
    verify_catalog(catalog, args.data_root)
    files = build(catalog)
    sources = {
        name: _sha256((args.data_root / name).read_bytes())
        for name in (SI447_CSV, ALL_ROWS_CSV, SIGNER_CSV)
    }
    files["sources.json"] = _json_bytes(sources)
    if args.check:
        stale = [
            name
            for name, data in files.items()
            if not (args.out / name).is_file() or (args.out / name).read_bytes() != data
        ]
        print(f"lệch: {stale}" if stale else f"khớp {len(files)} tệp")
        return 1 if stale else 0
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (args.out / name).write_bytes(data)
    for name in VOCABULARIES:
        summary = json.loads(files[f"{name}.json"])
        print(name, summary["sha256"][:12], json.dumps(summary["counts"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
