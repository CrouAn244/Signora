"""Đếm độc lập trên CSV VieSign thật (chỉ đọc); bỏ qua khi máy không có dữ liệu."""

import csv
import os
from collections import Counter
from pathlib import Path

import pytest

from ml.data.manifests import SAME_TAKE_AS_TEST, SUPPLEMENTAL_LABELS, load_manifest, main


def _root() -> Path | None:
    override = os.environ.get("SIGNORA_VIESIGN_ROOT")
    places = [Path(override)] if override else []
    places += [p / "data" / "VieSign10K" / "VieSign10K" for p in Path(__file__).parents]
    return next((p for p in places if (p / "ISLR_447_all_rows.csv").is_file()), None)


ROOT = _root()
pytestmark = pytest.mark.skipif(ROOT is None, reason="không có CSV VieSign thật")


def _rows(name: str) -> list[dict[str, str]]:
    assert ROOT is not None
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.parametrize(
    ("name", "column"),
    [
        ("ISLR_447classes_4252videos.csv", "split"),
        ("ISLR_447_all_rows.csv", "split_signer_independent"),
    ],
)
def test_source_counts(name: str, column: str) -> None:
    rows = [r for r in _rows(name) if r[column] != "excluded"]
    assert Counter(r[column] for r in rows) == {"train": 2344, "val": 1021, "test": 887}
    people = {p: {r["Signer"] for r in rows if r[column] == p} for p in ("train", "val", "test")}
    assert {p: len(s) for p, s in people.items()} == {"train": 25, "val": 13, "test": 12}
    assert not people["train"] & people["val"]
    assert not people["train"] & people["test"]
    assert not people["val"] & people["test"]
    published = {r["check"]: r["value"] for r in _rows("validation_checks.csv")}
    assert {v for k, v in published.items() if k.endswith("signer_overlap")} == {"0"}


def test_manifest_447_equals_source_minus_same_take_clips() -> None:
    expected = {
        (r["ID_video"], r["Meaning"], r["Signer"], r["split"])
        for r in _rows("ISLR_447classes_4252videos.csv")
    }
    dropped = {item for item in expected if item[0] in SAME_TAKE_AS_TEST}
    assert dropped == {("VTV2172", "phi_công", "6", "val")}
    manifest = load_manifest("evaluation-447")
    known = {(r.video_id, r.source_label, r.signer, r.role) for r in manifest.known}
    assert known == expected - dropped
    assert Counter(r.role for r in manifest.known) == {"train": 2344, "val": 1020, "test": 887}


def test_supplemental_labels_exist_in_source() -> None:
    labels = {r["Meaning"] for r in _rows("ISLR_447_all_rows.csv")}
    assert set(SUPPLEMENTAL_LABELS) <= labels


def test_committed_manifests_are_reproducible() -> None:
    assert main(["--data-root", str(ROOT), "--check"]) == 0
