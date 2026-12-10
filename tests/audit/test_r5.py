"""Class audit count regressions using synthetic metadata only."""

import csv
from pathlib import Path

import pytest
from test_viesign import api, inventory


@pytest.mark.parametrize("published_videos", ["2", "3"])
def test_excluded_class_counts_use_all_rows(
    source: Path, tmp_path: Path, published_videos: str
) -> None:
    with (source / "class_split_audit.csv").open("a", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerow(["extra", published_videos, "2", "0", "0", "0", "excluded"])

    result = api().analyze(inventory(source, tmp_path))
    mismatches = [
        issue for issue in result["validation_mismatches"] if issue["check"] == "class_split_audit"
    ]
    expected = (
        []
        if published_videos == "2"
        else [
            dict(
                check="class_split_audit",
                meaning="extra",
                field="videos",
                published="3",
                actual=2,
            )
        ]
    )
    assert mismatches == expected
