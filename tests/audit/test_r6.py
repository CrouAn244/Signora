"""R6 regressions using invented metadata and byte-only clips."""

import csv
import hashlib
from pathlib import Path
from typing import Any

import pytest
from test_viesign import api, decoder

from ml.audit.storage import CONFIG


def prepare(source: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        CONFIG,
        "reference",
        dict(
            clips=dict(train=1, val=1, test=1),
            signers=dict(train=1, val=1, test=1),
            classes=1,
            d5_classes=0,
        ),
    )
    with (source / "validation_checks.csv").open("a", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(
            [["train_val_signer_overlap", "0"], ["val_test_signer_overlap", "0"]]
        )
    with (source / "class_split_audit.csv").open("a", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerow(["extra", "2", "2", "0", "0", "0", "excluded"])
    (source / "video_raw/A5.mp4").write_bytes(b"distinct")


def measured(path: Path) -> dict[str, Any]:
    value = decoder(path)
    value["dhash"] = [
        hashlib.sha256(f"{path.name}:{i}".encode()).hexdigest()[:16] for i in range(3)
    ]
    return value


@pytest.mark.parametrize("change", ["none", "metadata_changed", "files_added", "files_removed"])
def test_source_changes_before_publish(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    prepare(source, monkeypatch)

    def changing(path: Path) -> dict[str, Any]:
        if path.name == "A1.mp4":
            if change == "metadata_changed":
                with (source / "class_split_audit.csv").open("a", encoding="utf-8") as stream:
                    stream.write("invented,1,1,0,0,0,excluded\n")
            elif change == "files_added":
                (source / "video_raw/new.mp4").write_bytes(b"invented")
            elif change == "files_removed":
                (source / "video_raw/Z9N.webm").unlink()
        return measured(path)

    out = tmp_path / "derived/sn-003"
    run = api().inventory(source, out, decoder=changing, backend="synthetic")
    assert run["consistent"] is (change == "none")
    assert run["source_changes"] == ([] if change == "none" else [change])
    assert api().analyze(out)["gate"] == (
        "technical_checks_pass_manual_review_pending" if change == "none" else "pending_decision"
    )


@pytest.mark.parametrize("damage", ["none", "missing", "duplicate", "unexpected"])
def test_class_audit_coverage(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    prepare(source, monkeypatch)
    path = source / "class_split_audit.csv"
    if damage == "missing":
        path.write_bytes(path.read_bytes().replace(b"extra,2,2,0,0,0,excluded\r\n", b""))
    elif damage in ("duplicate", "unexpected"):
        with path.open("a", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerow(
                ["extra", "2", "2", "0", "0", "0", "excluded"]
                if damage == "duplicate"
                else ["invented", "0", "0", "0", "0", "0", "excluded"]
            )
    out = tmp_path / "derived/sn-003"
    api().inventory(source, out, decoder=measured, backend="synthetic")
    result = api().analyze(out)
    issues = [i for i in result["validation_mismatches"] if i["check"] == "class_split_audit"]
    assert issues == (
        []
        if damage == "none"
        else [
            dict(
                check="class_split_audit",
                meaning="invented" if damage == "unexpected" else "extra",
                problem=damage,
            )
        ]
    )
    assert result["class_audit_coverage"] == dict(
        checked=1 if damage in ("missing", "duplicate") else 2, total=2
    )
    assert result["gate"] == (
        "technical_checks_pass_manual_review_pending" if damage == "none" else "pending_decision"
    )


def test_checklist_reports_actual_decode_status(source: Path, tmp_path: Path) -> None:
    def stops(path: Path) -> dict[str, Any]:
        value = measured(path)
        if path.name == "A1.mp4":
            value["decode_status"] = "unverified_stop"
        elif path.name == "A2.webm":
            value["decode_status"] = "read_error"
        return value

    out = tmp_path / "derived/sn-003"
    api().inventory(source, out, decoder=stops, backend="synthetic")
    checklist = tmp_path / "plan/sn-003-evidence/manual.md"
    api().sample(out, checklist)
    lines = checklist.read_text(encoding="utf-8").splitlines()
    unverified = next(line for line in lines if "A1.mp4 /" in line)
    failed = next(line for line in lines if "A2.webm /" in line)
    assert "unverified_stop" in unverified and "decode_error" not in unverified
    assert "read_error" in failed and "decode_error" in failed
