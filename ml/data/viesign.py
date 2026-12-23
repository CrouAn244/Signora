"""Đọc metadata VieSign với đúng cột split của từng CSV.

Bẫy: cột `split` của ISLR_447_all_rows.csv là bộ chia 1182 cũ, trùng người giữa các phần.
SI447 dùng `split` của tệp 4.252 dòng, hoặc `split_signer_independent` của tệp 7.664 dòng.
"""

import csv
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

SI447_CSV = "ISLR_447classes_4252videos.csv"
ALL_ROWS_CSV = "ISLR_447_all_rows.csv"
SIGNER_CSV = "signer_assignment.csv"
SPLIT_COLUMN = {SI447_CSV: "split", ALL_ROWS_CSV: "split_signer_independent"}

PARTITIONS = ("train", "val", "test")
EXCLUDED = "excluded"
UNKNOWN = "unknown"  # tệp chưa nhãn hoặc signer chưa được gán partition

REPO = Path(__file__).resolve().parents[2]
INVENTORY = REPO / "manifests" / "viesign" / "inventory.csv"


class DataError(ValueError):
    """Metadata thiếu, mâu thuẫn hoặc vi phạm giao thức chia tập."""


@dataclass(frozen=True, slots=True)
class SourceRow:
    video_id: str
    label: str
    signer: str
    row_partition: str  # train | val | test | excluded
    source_csv: str
    source_column: str


@dataclass(frozen=True, slots=True)
class Clip:
    """Một tệp video. signer_partition là partition của người ký, kể cả khi dòng là excluded."""

    video_id: str
    relative_path: str
    sha256: str
    label: str
    signer: str
    row_partition: str  # train | val | test | excluded | unknown
    signer_partition: str  # train | val | test | unknown
    source_csv: str
    source_column: str


Catalog = Mapping[str, Clip]


def _read(path: Path, required: Iterable[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise DataError(f"{path.name}: thiếu cột {sorted(missing)}")
        return list(reader)


def load_source(path: Path) -> dict[str, SourceRow]:
    """Đọc một trong hai CSV nhãn; tên tệp quyết định cột split."""
    try:
        column = SPLIT_COLUMN[path.name]
    except KeyError:
        raise DataError(f"{path.name}: không biết cột split nào đúng cho tệp này") from None
    allowed = PARTITIONS if path.name == SI447_CSV else (*PARTITIONS, EXCLUDED)
    rows: dict[str, SourceRow] = {}
    for raw in _read(path, ("ID_video", "Meaning", "Signer", column)):
        row = SourceRow(
            raw["ID_video"], raw["Meaning"], raw["Signer"], raw[column], path.name, column
        )
        if not (row.video_id and row.label and row.signer):
            raise DataError(f"{path.name}: dòng thiếu ID, nhãn hoặc signer ({row.video_id!r})")
        if row.row_partition not in allowed:
            raise DataError(f"{path.name}: {column}={row.row_partition!r} không hợp lệ")
        if row.video_id in rows:
            raise DataError(f"{path.name}: trùng ID {row.video_id}")
        rows[row.video_id] = row
    signer_partitions(rows.values())
    return rows


def signer_partitions(rows: Iterable[SourceRow]) -> dict[str, str]:
    """signer -> partition, suy từ các dòng thuộc benchmark; một người ở hai phần là lỗi."""
    found: dict[str, str] = {}
    for row in rows:
        if row.row_partition in PARTITIONS:
            previous = found.setdefault(row.signer, row.row_partition)
            if previous != row.row_partition:
                raise DataError(f"signer {row.signer} nằm ở cả {previous} và {row.row_partition}")
    return found


def load_catalog(inventory: Path = INVENTORY) -> dict[str, Clip]:
    """Danh mục canonical của mọi tệp video, từ inventory đã audit (SN-003)."""
    rows = _read(
        inventory,
        (
            "video_id",
            "relative_path",
            "sha256",
            "meaning",
            "signer",
            "row_partition",
            "signer_partition",
        ),
    )
    catalog: dict[str, Clip] = {}
    for raw in rows:
        labelled = raw["row_partition"] != UNKNOWN
        in_si447 = raw["row_partition"] in PARTITIONS
        source = (SI447_CSV if in_si447 else ALL_ROWS_CSV) if labelled else ""
        clip = Clip(
            raw["video_id"],
            raw["relative_path"],
            raw["sha256"],
            raw["meaning"],
            raw["signer"],
            raw["row_partition"],
            raw["signer_partition"],
            source,
            SPLIT_COLUMN.get(source, ""),
        )
        if clip.video_id in catalog:
            raise DataError(f"{inventory.name}: trùng ID {clip.video_id}")
        catalog[clip.video_id] = clip
    return catalog


@lru_cache(maxsize=1)
def default_catalog() -> Catalog:
    return load_catalog()


def verify_catalog(catalog: Catalog, data_root: Path) -> None:
    """Đối chiếu inventory với hai CSV nhãn và bảng signer gốc; lệch bất kỳ chỗ nào là lỗi."""
    everything = load_source(data_root / ALL_ROWS_CSV)
    si447 = load_source(data_root / SI447_CSV)
    if {k for k, row in everything.items() if row.row_partition != EXCLUDED} != set(si447):
        raise DataError("hai CSV không cùng tập ID SI447")
    for video_id, row in si447.items():
        other = everything[video_id]
        if (row.label, row.signer, row.row_partition) != (
            other.label,
            other.signer,
            other.row_partition,
        ):
            raise DataError(f"hai CSV lệch nhau ở {video_id}")

    signers = signer_partitions(si447.values())
    for raw in _read(data_root / SIGNER_CSV, ("Signer", "benchmark_split")):
        split = raw["benchmark_split"]
        if signers.get(raw["Signer"], "not_in_benchmark") != split:
            raise DataError(f"{SIGNER_CSV}: signer {raw['Signer']} lệch partition")

    if {k for k, clip in catalog.items() if clip.row_partition != UNKNOWN} != set(everything):
        raise DataError("inventory và CSV không cùng tập ID có nhãn")
    for video_id, row in everything.items():
        clip = catalog[video_id]
        expected = (
            row.label,
            row.signer,
            row.row_partition,
            signers.get(row.signer, UNKNOWN),
        )
        if (clip.label, clip.signer, clip.row_partition, clip.signer_partition) != expected:
            raise DataError(f"inventory lệch CSV ở {video_id}")


_THOUSANDS = re.compile(r"^\d{1,3}(_0{3})+$")
_DATE = re.compile(r"_(\d{1,2})_(\d{1,2})$")


def display_label(source_label: str) -> str:
    """`bệnh_viện` -> `bệnh viện`; `10_000` -> `10.000`; `..._30_4` -> `... 30/4`. Giữ dấu."""
    text = unicodedata.normalize("NFC", source_label).strip()
    if _THOUSANDS.match(text):
        return text.replace("_", ".")
    text = _DATE.sub(r" \1/\2", text)
    return " ".join(text.replace("_", " ").split())
