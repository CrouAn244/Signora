"""R8 late source changes, using synthetic metadata, bytes and signatures only."""

import csv
import json
from pathlib import Path
from typing import Any

import pytest
from test_r6 import measured, prepare
from test_viesign import api


@pytest.fixture
def late_run(source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Path]:
    prepare(source, monkeypatch)
    # Keep one known byte duplicate pair, with complete synthetic signatures.
    (source / "video_raw/A5.mp4").write_bytes(b"copy")
    return api(), tmp_path / "derived/sn-003"


@pytest.mark.parametrize(
    "change", ["none", "files_changed", "files_removed", "files_added", "metadata_changed"]
)
@pytest.mark.parametrize("old_manifest", [False, True])
def test_manifest_requires_consistent_source(
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    late_run: tuple[Any, Path],
    change: str,
    old_manifest: bool,
) -> None:
    module, out = late_run
    original = module.write_csv

    def writing(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path == out / "inventory.csv":
            if change == "files_changed":
                (source / "video_raw/A4.webm").write_bytes(b"changed synthetic bytes")
            elif change == "files_removed":
                (source / "video_raw/A4.webm").unlink()
            elif change == "files_added":
                (source / "video_raw/new.mp4").write_bytes(b"invented")
            elif change == "metadata_changed":
                with (source / "class_split_audit.csv").open("a", encoding="utf-8") as stream:
                    stream.write("invented,1,1,0,0,0,excluded\n")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(module, "write_csv", writing)
    run = module.inventory(source, out, decoder=measured, backend="synthetic")
    assert run["consistent"] is (change == "none")
    manifest = out / "manifest.csv"
    if old_manifest:
        manifest.write_text("obsolete manifest\n", encoding="utf-8")
    summary = module.analyze(out)
    assert json.loads((out / "summary.json").read_text(encoding="utf-8")) == summary
    if change == "none":
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            shared = list(csv.DictReader(stream))
        assert len(shared) == run["expected"]
        assert all(len(r["sha256"]) == 64 for r in shared)
        assert summary["byte_duplicate_groups"] == [["A4.webm", "A5.mp4"]]
    else:
        assert not manifest.exists()
        assert summary["gate"] == "pending_decision"
        assert summary["manifest_export"] == dict(status="blocked", reason="inconsistent_source")
        assert summary["source_changes"] == [change]


def test_late_changed_clip_excluded_from_duplicates(
    source: Path, monkeypatch: pytest.MonkeyPatch, late_run: tuple[Any, Path]
) -> None:
    module, out = late_run
    original = module.write_csv

    def writing(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path == out / "inventory.csv":
            (source / "video_raw/A4.webm").write_bytes(b"changed synthetic bytes")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(module, "write_csv", writing)
    module.inventory(source, out, decoder=measured, backend="synthetic")
    summary = module.analyze(out)
    assert summary["byte_duplicate_groups"] == []
    assert summary["coverage"]["sha256"] == 5
    assert summary["coverage"]["dhash"] == 5
    with (out / "suspects.csv").open(encoding="utf-8-sig", newline="") as stream:
        assert all("A4.webm" not in str(r) for r in csv.DictReader(stream))
