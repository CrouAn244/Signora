"""Synthetic audit oracles: no source videos or source metadata are accessed."""

import csv
import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest


def api() -> Any:
    return importlib.import_module("ml.audit.viesign")


def csv_file(path: Path, fields: list[str], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    root.mkdir()
    (root / "video_raw").mkdir()
    fields = ["ID_video", "Meaning", "Duration (s)", "split", "Signer"]
    csv_file(
        root / "ISLR_447classes_4252videos.csv",
        fields,
        [
            ["A1", "hello", "1", "train", "s1"],
            ["A2", "hello", "1", "val", "s2"],
            ["A3", "hello", "1", "test", "s3"],
        ],
    )
    csv_file(
        root / "ISLR_447_all_rows.csv",
        [*fields, "split_signer_independent"],
        [
            ["A1", "hello", "1", "test", "s1", "train"],
            ["A2", "hello", "1", "train", "s2", "val"],
            ["A3", "hello", "1", "val", "s3", "test"],
            ["A4", "extra", "1", "train", "s3", "excluded"],
            ["A5", "extra", "1", "train", "s1", "excluded"],
        ],
    )
    csv_file(
        root / "signer_assignment.csv",
        ["Signer", "all_videos", "benchmark_videos", "benchmark_split"],
        [["s1", "2", "1", "train"], ["s2", "1", "1", "val"], ["s3", "2", "1", "test"]],
    )
    csv_file(
        root / "validation_checks.csv",
        ["check", "value"],
        [
            ["train_test_signer_overlap", "0"],
            ["duplicate_video_ids", "0"],
            ["classes_present_in_all_three_splits", "1"],
        ],
    )
    csv_file(
        root / "class_split_audit.csv",
        ["Meaning", "videos", "signers", "train", "val", "test", "status"],
        [["hello", "3", "3", "1", "1", "1", "retained"]],
    )
    (root / "split_summary.json").write_text(
        json.dumps(
            {
                "input_videos": 5,
                "classes": 2,
                "signers": 3,
                "retained_classes": 1,
                "retained_videos": 3,
                "excluded_videos": 2,
            }
        ),
        encoding="utf-8",
    )
    for name, content in [
        ("A1.mp4", b"one"),
        ("A2.webm", b"two"),
        ("A3.mp4", b"three"),
        ("A4.webm", b"copy"),
        ("A5.mp4", b"copy"),
        ("Z9N.webm", b"unknown"),
    ]:
        (root / "video_raw" / name).write_bytes(content)
    return root


def decoder(path: Path) -> dict[str, Any]:
    return dict(
        decode_status="expected_stop",
        backend="synthetic",
        codec="fake",
        fps=20.0,
        frames_metadata=20,
        frames_decoded=20,
        width=32,
        height=24,
        duration_estimate=1.0,
        orientation="unknown",
        auto_rotation="unknown",
        dhash=["aaaaaaaaaaaaaaaa"] * 3,
        signature_status="complete",
        signature_indices=[5, 10, 15],
    )


def inventory(source: Path, tmp_path: Path) -> Path:
    out = tmp_path / "derived" / "sn-003"
    api().inventory(source, out, decoder=decoder, backend="synthetic")
    return out


def test_correct_split_and_test_signer_excluded(source: Path) -> None:
    result = api().read_metadata(source)
    assert result["records"]["A1"]["row_partition"] == "train"
    assert result["records"]["A1"]["split_1182"] == "test"
    assert result["records"]["A4"]["row_partition"] == "excluded"
    assert result["records"]["A4"]["signer_partition"] == "test"
    assert result["records"]["A4"]["learning_allowed"] is False
    assert result["issues"] == []


def test_metadata_ambiguity_and_cross_csv_mismatch(source: Path) -> None:
    path = source / "ISLR_447_all_rows.csv"
    with path.open("a", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(
            [
                ["A1", "different", "1", "train", "s9", "val"],
                ["", "empty", "1", "train", "s1", "excluded"],
            ]
        )
    result = api().read_metadata(source)
    assert "A1" not in result["records"]
    assert {"duplicate_id", "empty_id", "ambiguous_join"} <= {
        issue["code"] for issue in result["issues"]
    }
    assert result["records"]["A4"]["learning_allowed"] is False


def test_inventory_join_hash_and_unlabelled(source: Path, tmp_path: Path) -> None:
    (source / "video_raw" / "A1.webm").write_bytes(b"other")
    (source / "video_raw" / "A2.webm").unlink()
    out = inventory(source, tmp_path)
    rows = api().load_complete(out)[1]
    by_name = {row["relative_path"]: row for row in rows}
    assert by_name["A1.mp4"]["metadata_status"] == "duplicate_stem"
    assert by_name["Z9N.webm"]["metadata_status"] == "missing_row"
    assert by_name["Z9N.webm"]["learning_allowed"] is False
    assert len(by_name["A4.webm"]["sha256"]) == 64
    run = api().load_complete(out)[0]
    assert run["missing_video_ids"] == ["A2"]
    assert run["processed"] == run["expected"] == 6


def test_test_signer_copy_outside_benchmark_blocks_gate(source: Path, tmp_path: Path) -> None:
    out = inventory(source, tmp_path)
    summary = api().analyze(out)
    assert summary["gate"] == "pending_decision"
    assert ["A4.webm", "A5.mp4"] in summary["test_signer_links"]
    assert summary["baseline"]["clips"] == {"train": 1, "val": 1, "test": 1}
    assert summary["baseline"]["d5_classes"] == 0
    assert summary["baseline"]["signer_overlaps"]["train_test"] == 0
    assert summary["d6"]["extra"]["test"] == 1
    assert summary["unlabelled_files"] == 1
    assert summary["excluded_rows"] == 2
    assert summary["published_discrepancy"]["status"] == "unexplained"


def row(name: str, hashes: list[str] | None, duration: float) -> dict[str, Any]:
    return dict(relative_path=name, dhash=hashes, duration_estimate=duration)


def test_visual_candidates_cross_extension_boundaries_and_no_transitive_merge() -> None:
    result = api().visual_candidates(
        [
            row("a.mp4", ["123456789abc0000", "23456789abcd0000", "3456789abcde0000"], 1),
            row("b.webm", ["123456789abc003f", "23456789abcd003f", "3456789abcde003f"], 1.5),
            row("c.mp4", ["123456789abc0fff", "23456789abcd0fff", "3456789abcde0fff"], 2),
            row("missing.mp4", None, 1),
            row("far.mp4", ["ffffffffffffffff"] * 3, 1),
        ]
    )
    assert [(pair["left"], pair["right"]) for pair in result["pairs"]] == [
        ("a.mp4", "b.webm"),
        ("b.webm", "c.mp4"),
    ]
    assert result["pairs"][0]["distances"] == [6, 6, 6]
    assert all(pair["status"] == "unreviewed_candidate" for pair in result["pairs"])
    assert result["eligible_files"] == 3
    assert result["low_variation"] == ["far.mp4"]
    assert result["missing_signature_or_duration"] == ["missing.mp4"]


def test_resume_checks_content_csv_backend_and_config(source: Path, tmp_path: Path) -> None:
    out = inventory(source, tmp_path)
    calls: list[str] = []

    def tracked(path: Path) -> dict[str, Any]:
        calls.append(path.name)
        return decoder(path)

    api().inventory(source, out, decoder=tracked, backend="synthetic")
    assert calls == []
    # Same ID and byte length: checking only filenames/sizes must not allow stale decode reuse.
    (source / "video_raw" / "A1.mp4").write_bytes(b"ONE")
    api().inventory(source, out, decoder=tracked, backend="synthetic")
    assert calls == ["A1.mp4"]
    calls.clear()
    path = source / "validation_checks.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    api().inventory(source, out, decoder=tracked, backend="synthetic")
    assert len(calls) == 6
    calls.clear()
    api().inventory(source, out, decoder=tracked, backend="different")
    assert len(calls) == 6


def test_interrupted_checkpoint_not_published(source: Path, tmp_path: Path) -> None:
    out = tmp_path / "derived" / "sn-003"
    calls = 0

    def interrupted(path: Path) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return decoder(path)

    with pytest.raises(KeyboardInterrupt):
        api().inventory(source, out, decoder=interrupted, backend="synthetic")
    with pytest.raises(ValueError, match="incomplete"):
        api().analyze(out)
    with pytest.raises(ValueError, match="incomplete"):
        api().sample(out, tmp_path / "plan/sn-003-evidence/manual-review.md")
    api().inventory(source, out, decoder=decoder, backend="synthetic")
    assert api().load_complete(out)[0]["complete"] is True


@pytest.mark.parametrize("command", ["inventory", "analyze", "sample"])
def test_write_guard_resolves_data_aliases(source: Path, tmp_path: Path, command: str) -> None:
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(source, target_is_directory=True)
    except OSError:
        # Windows junctions do not require symlink privileges.
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(alias), str(source)], capture_output=True, check=False
        )
        assert result.returncode == 0
    out = alias / "derived/sn-003"
    with pytest.raises(ValueError, match="forbidden"):
        if command == "inventory":
            api().inventory(source, out, decoder=decoder, backend="synthetic")
        elif command == "analyze":
            api().analyze(out)
        else:
            api().sample(out, tmp_path / "plan/sn-003-evidence/manual-review.md")
    assert not (source / "derived").exists()


def test_repo_destination_and_existing_target_alias_rejected(source: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="forbidden"):
        api().inventory(
            source,
            Path(__file__).resolve().parents[2] / "derived/sn-003",
            decoder=decoder,
            backend="synthetic",
        )
    out = inventory(source, tmp_path)
    try:
        (out / "summary.json").symlink_to(source / "split_summary.json")
    except OSError:
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(out / "summary.json"), str(source)],
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0
    before = (source / "split_summary.json").read_bytes()
    with pytest.raises(ValueError, match="forbidden"):
        api().analyze(out)
    assert (source / "split_summary.json").read_bytes() == before


def test_sample_preserves_filled_checklist_and_manifest_allowlist(
    source: Path, tmp_path: Path
) -> None:
    out = inventory(source, tmp_path)
    api().analyze(out)
    checklist = tmp_path / "plan/sn-003-evidence/manual-review.md"
    selected = api().sample(out, checklist, seed=7)
    text = checklist.read_text(encoding="utf-8")
    assert "NOT VERIFIED" in text
    assert len(selected) == len(set(selected)) == 6
    assert {"A1.mp4", "A2.webm"} <= set(selected)
    checklist.write_text(text + "\nAn: opened, checked.\n", encoding="utf-8")
    saved = checklist.read_bytes()
    assert api().sample(out, checklist, seed=7) == selected
    assert checklist.read_bytes() == saved
    with (out / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert set(reader.fieldnames or []) == {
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
        }
        assert len(list(reader)) == 6


def test_d5_threshold_loss_and_validation_independently_checked(
    source: Path, tmp_path: Path
) -> None:
    csv_file(
        source / "validation_checks.csv", ["check", "value"], [["train_test_signer_overlap", "99"]]
    )
    out = inventory(source, tmp_path)
    summary = api().analyze(out)
    assert summary["validation_mismatches"]
    assert summary["gate"] == "pending_decision"
    impact = api().benchmark_impact(
        [
            dict(meaning="x", row_partition=split, technical_eligible=(i != 0))
            for split, count in [("train", 6), ("val", 2), ("test", 2)]
            for i in range(count)
        ]
    )
    assert impact["baseline_d5_classes"] == 1
    assert impact["eligible_d5_classes"] == 0
    assert impact["d5_lost"] == ["x"]
    assert impact["zero_sample_classes"] == []


def test_cli_help_and_missing_decoder_are_dev_safe(tmp_path: Path, source: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "ml.audit.viesign", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "inventory" in result.stdout
    # Block decoder import independently of whether this test profile has cv2 installed.
    code = (
        "import sys; sys.modules['cv2']=None; from ml.audit.viesign import main; "
        "sys.exit(main(sys.argv[1:]))"
    )
    out = tmp_path / "derived/sn-003"
    result = subprocess.run(
        [sys.executable, "-c", code, "inventory", "--data-root", str(source), "--out", str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "app" in result.stderr
    assert not (out / "inventory.csv").exists()
