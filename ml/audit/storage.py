"""Destination containment, atomic evidence writes and source digests."""

import csv
import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
SCHEMA = 2
CONFIG: dict[str, Any] = {
    "hamming": 6,
    "duration_window": 0.5,
    "max_pairs_written": 200000,
    "gray": "BGR2GRAY",
    "resize": "INTER_AREA:9x8",
    "rotation": "opencv_orientation_auto_disabled",
    "capture_backend": "FFMPEG",
    "positions": [0.25, 0.5, 0.75],
    "fps_min": 10,
    "fps_max": 60,
    "duration_delta": 0.25,
    "reference": {
        "clips": {"train": 2344, "val": 1021, "test": 887},
        "signers": {"train": 25, "val": 13, "test": 12},
        "classes": 447,
        "d5_classes": 94,
    },
}
MANIFEST = [
    "relative_path",
    "video_id",
    "extension",
    "size_bytes",
    "sha256",
    "decode_status",
    "fps",
    "frames_metadata",
    "frames_decoded",
    "width",
    "height",
    "duration_estimate",
    "orientation",
    "auto_rotation",
    "backend",
    "codec",
    "meaning",
    "signer",
    "row_partition",
    "signer_partition",
    "metadata_status",
    "flags",
    "split_1182",
    "metadata_source",
    "split_column",
]


def guard(path: Path, data_root: Path | None = None, *, checklist: bool = False) -> Path:
    resolved = path.resolve()
    # Test the resolved destination AND its spelling: aliases must not bypass data boundaries.
    for candidate in (path.absolute(), resolved):
        if any(part.casefold() == "data" for part in candidate.parts):
            raise ValueError("forbidden destination: data")
        if data_root is not None and candidate.is_relative_to(data_root.resolve()):
            raise ValueError("forbidden destination: source root")
        if any((parent / ".git").exists() for parent in (candidate, *candidate.parents)):
            raise ValueError("forbidden destination: repository")
    if checklist and (
        resolved.suffix != ".md" or resolved.parent.parts[-2:] != ("plan", "sn-003-evidence")
    ):
        raise ValueError("checklist must be in plan/sn-003-evidence")
    return resolved


def guard_output(out: Path, data_root: Path | None = None) -> Path:
    resolved = guard(out, data_root)
    if resolved.parts[-2:] != ("derived", "sn-003"):
        raise ValueError("output must be derived/sn-003")
    # Validate existing file aliases before any mutation, including temporary destinations.
    if resolved.exists():
        for child in resolved.iterdir():
            guard(child, data_root)
            if child.resolve().parent != resolved:
                raise ValueError("forbidden destination: output child escapes derived directory")
    return resolved


def digest(path: Path) -> str:
    hashed = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            hashed.update(block)
    return hashed.hexdigest()


def stable_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_text(path: Path, text: str, data_root: Path | None = None) -> None:
    guard(path, data_root)
    if path.resolve().parent != path.parent.resolve():
        raise ValueError("forbidden destination: output alias escapes derived directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(text)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, value: Any, data_root: Path | None = None) -> None:
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False), data_root)


@contextmanager
def csv_sink(path: Path, fields: list[str]) -> Iterator[Callable[[dict[str, Any]], None]]:
    guard(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()

            def emit(row: dict[str, Any]) -> None:
                writer.writerow(
                    {
                        key: json.dumps(value) if isinstance(value, (list, dict)) else value
                        for key, value in row.items()
                        if key in fields
                    }
                )

            yield emit
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    with csv_sink(path, fields) as emit:
        for row in rows:
            emit(row)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))
