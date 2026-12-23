"""Protocol and persistence edge cases with small independently counted fixtures."""

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from test_viesign import api, csv_file, decoder, inventory


def test_cross_csv_fields_and_retained_ids(source: Path) -> None:
    fields = ["ID_video", "Meaning", "Duration (s)", "split", "Signer"]
    csv_file(
        source / "ISLR_447classes_4252videos.csv",
        fields,
        [
            ["A1", "wrong", "1", "val", "other"],
            ["missing", "hello", "1", "test", "s3"],
        ],
    )
    result = api().read_metadata(source)
    assert {
        issue.get("field") for issue in result["issues"] if issue["code"] == "cross_csv_mismatch"
    } == {"Meaning", "Signer", "split_signer_independent"}
    mismatch = next(i for i in result["issues"] if i["code"] == "retained_id_mismatch")
    assert mismatch["only_benchmark"] == ["missing"]
    assert mismatch["only_all_rows"] == ["A2", "A3"]
    assert result["records"]["A1"]["learning_allowed"] is False


def test_manifest_suspect_flags_and_technical_impact(source: Path, tmp_path: Path) -> None:
    out = inventory(source, tmp_path)
    api().analyze(out)
    import csv

    with (out / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = {r["relative_path"]: r for r in csv.DictReader(stream)}
    assert "byte_duplicate" in rows["A4.webm"]["flags"]
    assert "test_signer_link" in rows["A5.mp4"]["flags"]


def test_split_summary_counts_checked(source: Path, tmp_path: Path) -> None:
    path = source / "split_summary.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["splits"] = {"train": {"videos": 99, "signers": 1, "classes": 1}}
    path.write_text(json.dumps(payload), encoding="utf-8")
    result = api().analyze(inventory(source, tmp_path))
    assert any(
        issue["check"] == "split_summary.splits" for issue in result["validation_mismatches"]
    )


def test_hash_failure_counted_without_decode(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ml.audit.storage import digest

    def failing(path: Path) -> str:
        if path.name == "A1.mp4":
            raise PermissionError(13, "synthetic denial")
        return digest(path)

    monkeypatch.setattr(api(), "digest", failing)
    out = inventory(source, tmp_path)
    run, rows, _ = api().load_complete(out)
    assert run["hash_errors"] == 1
    row = next(r for r in rows if r["relative_path"] == "A1.mp4")
    assert row["sha256"] == ""
    assert row["decode_status"] == "hash_error"
    result = api().analyze(out)
    assert result["gate"] == "pending_decision"
    assert result["coverage"]["sha256"] == 5


def test_incompatible_config_and_torn_checkpoint_reprocessed(source: Path, tmp_path: Path) -> None:
    out = inventory(source, tmp_path)
    checkpoint = out / "checkpoint.json"
    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    payload["identity"]["config"]["hamming"] = 99
    checkpoint.write_text(json.dumps(payload), encoding="utf-8")
    calls: list[str] = []

    def tracked(path: Path) -> dict[str, Any]:
        calls.append(path.name)
        return decoder(path)

    api().inventory(source, out, decoder=tracked, backend="synthetic")
    assert len(calls) == 6
    checkpoint.write_text('{"identity":', encoding="utf-8")
    calls.clear()
    api().inventory(source, out, decoder=tracked, backend="synthetic")
    assert len(calls) == 6
    (out / "inventory.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="modified"):
        api().analyze(out)


def test_sample_deterministic_for_reordered_inventory(source: Path, tmp_path: Path) -> None:
    out = inventory(source, tmp_path)
    checklist = tmp_path / "plan/sn-003-evidence/manual-review.md"
    first = api().sample(out, checklist, seed=3)
    checklist.unlink()
    path = out / "inventory.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(list(reversed(rows))), encoding="utf-8")
    from ml.audit.storage import digest

    run_path = out / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run["inventory_digest"] = digest(path)
    run_path.write_text(json.dumps(run), encoding="utf-8")
    assert api().sample(out, checklist, seed=3) == first
    assert "core_coverage" in checklist.read_text(encoding="utf-8")


def test_missing_seventh_hash_bit_or_duration_outside_window_not_candidate() -> None:
    rows = [
        dict(relative_path=name, dhash=[value] * 3, duration_estimate=duration)
        for name, value, duration in [
            ("a.mp4", "0000000000000000", 1),
            ("b.webm", "000000000000007f", 1),
            ("c.mp4", "0000000000000000", 1.50001),
        ]
    ]
    result = api().visual_candidates(rows)
    assert result["pairs"] == []


def test_output_child_alias_cannot_escape_derived(source: Path, tmp_path: Path) -> None:
    out = inventory(source, tmp_path)
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    alias = out / "run.json.tmp"
    try:
        alias.symlink_to(unrelated, target_is_directory=True)
    except OSError:
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(alias), str(unrelated)],
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0
    with pytest.raises(ValueError, match="forbidden"):
        api().inventory(source, out, decoder=decoder, backend="synthetic")
    assert list(unrelated.iterdir()) == []
