"""R2 regressions using only invented metadata, bytes and signatures."""

import csv
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import pytest
from test_decode import CV
from test_viesign import api, decoder, inventory, row

from ml.audit.storage import CONFIG, atomic_text, guard, guard_output, stable_digest


def test_f1_workspace_and_exclusive_temporary(tmp_path: Path) -> None:
    for name in ("Signora", ".worktrees/other"):
        repo = tmp_path / name
        repo.mkdir(parents=True)
        (repo / ".git").write_text("gitdir: invented", encoding="utf-8")
        for target, checklist in [
            (repo / "derived/sn-003", False),
            (repo / "plan/sn-003-evidence/manual.md", True),
        ]:
            with pytest.raises(ValueError, match="forbidden"):
                guard(target, checklist=checklist)
    with pytest.raises(ValueError):
        guard(tmp_path / "Signora/docs/plan/sn-003-evidence/manual.md", checklist=True)
    out = tmp_path / "derived/sn-003"
    out.mkdir(parents=True)
    sentinel = tmp_path / "original"
    sentinel.write_text("before", encoding="utf-8")
    os.link(sentinel, out / "summary.json.tmp")
    atomic_text(out / "summary.json", "after")
    assert sentinel.read_text(encoding="utf-8") == "before"


def find_workspace(start: Path) -> Path | None:
    return next(
        (
            path
            for path in (start, *start.parents)
            if (path / "plan").is_dir() and (path / "Signora").is_dir()
        ),
        None,
    )


def test_f1_real_paths_readonly() -> None:
    workspace = find_workspace(Path(__file__).resolve())
    if workspace is None:
        pytest.skip("real workspace markers plan/ and Signora/ unavailable")
    assert (workspace / "derived/sn-003").is_dir()
    assert guard_output(workspace / "derived/sn-003") == workspace / "derived/sn-003"
    checklist = workspace / "plan/sn-003-evidence/manual-review.md"
    assert checklist.is_file()
    assert guard(checklist, checklist=True) == checklist


def test_workspace_markers_support_nested_review_copy(tmp_path: Path) -> None:
    (tmp_path / "plan").mkdir()
    (tmp_path / "Signora").mkdir()
    nested = tmp_path / ".worktrees/_codex/review/tests/audit/test_r2.py"
    assert find_workspace(nested) == tmp_path
    assert find_workspace(tmp_path / "unrelated") == tmp_path
    assert find_workspace(tmp_path.parent) is None


def test_f2_independent_baseline_and_required_checks(source: Path, tmp_path: Path) -> None:
    summary = api().analyze(inventory(source, tmp_path))
    assert summary["reference_mismatches"]
    assert summary["gate"] == "pending_decision"
    assert any(r["problem"] == "missing" for r in summary["validation_mismatches"])
    assert summary["test_signer_verification"]["status"] == "incomplete"


@pytest.mark.parametrize("damage", ["none", "missing", "duplicate", "unknown", "coverage"])
def test_f2_gate_with_consistent_small_reference(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    monkeypatch.setitem(
        CONFIG,
        "reference",
        {
            "clips": {"train": 1, "val": 1, "test": 1},
            "signers": {"train": 1, "val": 1, "test": 1},
            "classes": 1,
            "d5_classes": 0,
        },
    )
    path = source / "validation_checks.csv"
    with (source / "class_split_audit.csv").open("a", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerow(["extra", "2", "2", "0", "0", "0", "excluded"])
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerows([["train_val_signer_overlap", "0"], ["val_test_signer_overlap", "0"]])
        if damage == "duplicate":
            writer.writerow(["duplicate_video_ids", "0"])
        if damage == "unknown":
            writer.writerow(["unrecognised", "0"])
    if damage == "missing":
        content = path.read_bytes().replace(b"val_test_signer_overlap,0\r\n", b"")
        path.write_bytes(content)
    (source / "video_raw/A5.mp4").write_bytes(b"distinct")

    def measured(path: Path) -> dict[str, Any]:
        value = decoder(path)
        value["dhash"] = [
            hashlib.sha256(f"{path.name}:{i}".encode()).hexdigest()[:16] for i in range(3)
        ]
        if damage == "coverage" and path.name == "A3.mp4":
            value["dhash"] = None
        return value

    out = tmp_path / "derived/sn-003"
    api().inventory(source, out, decoder=measured, backend="synthetic")
    result = api().analyze(out)
    assert not result["reference_mismatches"]
    assert result["gate"] == (
        "technical_checks_pass_manual_review_pending" if damage == "none" else "pending_decision"
    )


def test_f3_resume_join_parity_add_remove(source: Path, tmp_path: Path) -> None:
    out = inventory(source, tmp_path)
    extra = source / "video_raw/A1.webm"
    for add in (True, False):
        if add:
            extra.write_bytes(b"invented")
        else:
            extra.unlink()
        api().inventory(source, out, decoder=decoder, backend="synthetic")
        resumed = api().load_complete(out)[1]
        fresh = tmp_path / ("added" if add else "removed") / "derived/sn-003"
        api().inventory(source, fresh, decoder=decoder, backend="synthetic")
        assert resumed == api().load_complete(fresh)[1]


def test_f4_ambiguous_test_evidence_and_manifest(source: Path, tmp_path: Path) -> None:
    with (source / "ISLR_447_all_rows.csv").open("a", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerow(["A4", "conflict", "1", "train", "s1", "excluded"])
    (source / "video_raw/Z9N.webm").write_bytes(b"copy")
    out = inventory(source, tmp_path)
    result = api().analyze(out)
    assert ["A4.webm", "Z9N.webm"] in result["test_signer_links"]
    with (out / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        assert "learning_allowed" not in next(csv.reader(stream))
    meta = api().read_metadata(source)
    assert meta["records"]["A5"]["learning_allowed"] is False


def test_f5_source_changed_and_incomplete_loader(source: Path, tmp_path: Path) -> None:
    def changing(path: Path) -> dict[str, Any]:
        if path.name == "A1.mp4":
            path.write_bytes(b"longer invented bytes")
        return decoder(path)

    out = tmp_path / "derived/sn-003"
    api().inventory(source, out, decoder=changing, backend="synthetic")
    run, rows, _ = api().load_complete(out)
    assert rows[0]["decode_status"] == "source_changed_during_audit"
    run["missing"] = 1
    (out / "run.json").write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete"):
        api().load_complete(out)


@pytest.mark.parametrize("damage", ["missing", "signature", "codec"])
def test_f5_malformed_measurement_not_reused(source: Path, tmp_path: Path, damage: str) -> None:
    out = inventory(source, tmp_path)
    journal = out / "checkpoint.jsonl"
    records = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    measurement = records[0]["measurement"]
    if damage == "missing":
        measurement.pop("decode_status")
    elif damage == "signature":
        measurement["dhash"] = ["not-a-signature"]
    else:
        measurement["codec"] = 42
    journal.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    calls = []

    def tracked(path: Path) -> dict[str, Any]:
        calls.append(path.name)
        return decoder(path)

    api().inventory(source, out, decoder=tracked, backend="synthetic")
    assert "A1.mp4" in calls


def test_f6_exact_index_and_low_variation() -> None:
    rng = random.Random(11)
    rows = [row(str(i), [f"{rng.getrandbits(64):016x}" for _ in range(3)], 1) for i in range(300)]
    rows += [row("flat", ["aaaaaaaaaaaaaaaa"] * 3, 1)]
    result = api().visual_candidates(rows)
    assert result["compared_pairs"] < 1000
    assert result["low_variation"] == ["flat"]
    assert result["eligible_files"] == 300
    assert result["pairs"] == []


def test_f7_split_loss_and_d6_missing(source: Path, tmp_path: Path) -> None:
    impact = api().benchmark_impact(
        [
            dict(
                meaning="x",
                row_partition=s,
                technical_eligible=(s != "val"),
                pending_reason="decode",
            )
            for s in ("train", "val", "test")
        ]
    )
    assert impact["zero_sample_splits"] == [{"meaning": "x", "split": "val"}]
    assert impact["split_class_status"]["x"]["val"]["pending"] == 1
    (source / "video_raw/A5.mp4").unlink()
    result = api().analyze(inventory(source, tmp_path))
    assert result["d6_stages"]["extra"]["source_rows"] == 2
    assert result["d6_stages"]["extra"]["matched_files"] == 1
    assert result["d6_stages"]["extra"]["train_val_candidates"] == 0


def test_f8_sampling_verified_longest_existing_and_summary(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(path: Path) -> dict[str, Any]:
        result = decoder(path)
        if path.name == "Z9N.webm":
            result.update(decode_status="read_error", duration_estimate=999)
        return result

    out = tmp_path / "derived/sn-003"
    api().inventory(source, out, decoder=broken, backend="synthetic")
    api().analyze(out)
    monkeypatch.setattr(api(), "summarize", lambda *a: pytest.fail("sample recomputed summary"))
    checklist = tmp_path / "plan/sn-003-evidence/manual.md"
    selected = api().sample(out, checklist, seed=1)
    text = checklist.read_text(encoding="utf-8")
    longest = next(line for line in text.splitlines() if "longest_by_measured_duration" in line)
    assert "Z9N.webm" not in longest
    assert "technical_flags" in text
    assert api().sample(out, checklist, seed=999) == selected


def test_f9_provenance_status_coverage_and_missing_ambiguous(source: Path, tmp_path: Path) -> None:
    with (source / "ISLR_447_all_rows.csv").open("a", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows([["absent", "x", "1", "train", "s1", "excluded"]] * 2)
    out = inventory(source, tmp_path)
    run, _, _ = api().load_complete(out)
    assert " -m ml.audit.viesign inventory " in run["command"]
    assert "file_fingerprints" not in run
    assert "absent" in run["missing_video_ids"]
    summary = api().analyze(out)
    assert summary["metadata_status"]["labelled"] == 5
    assert {
        "frames_metadata",
        "frames_decoded",
        "width",
        "height",
        "codec",
        "auto_rotation",
    } <= summary["coverage"].keys()
    assert {"fps_min", "fps_max", "duration_delta"} <= CONFIG.keys()


def test_f10_independent_oracles() -> None:
    a = ["123456789abcdef0", "fedcba9876543210", "5555555555555555"]
    for index in (1, 2):
        b = a.copy()
        b[index] = f"{int(b[index], 16) ^ 127:016x}"
        assert api().visual_candidates([row("a", a, 1), row("b", b, 1)])["pairs"] == []
    rows = [
        dict(meaning="x", row_partition=s, technical_eligible=not (s == "train" and i == 0))
        for s, n in [("train", 6), ("val", 2), ("test", 2)]
        for i in range(n)
    ]
    impact = api().benchmark_impact(rows)
    assert impact["hypothetical_eligible"]["x"] == {"train": 5, "val": 2, "test": 2}
    assert impact["d5_lost"] == ["x"]
    assert stable_digest([{"size": 3, "sha": "one"}]) != stable_digest([{"size": 3, "sha": "two"}])
    result = api().visual_candidates([row("a", a, 1), row("b", a, 1.5)])
    assert result["pairs"][0]["distances"] == [0, 0, 0]


@pytest.mark.parametrize("kind", ["byte", "dhash"])
def test_f10_unknown_counterpart_blocks_protocol(source: Path, tmp_path: Path, kind: str) -> None:
    signatures = ["123456789abcdef0", "fedcba9876543210", "5555555555555555"]

    def measured(path: Path) -> dict[str, Any]:
        value = decoder(path)
        value["dhash"] = signatures if path.name in ("A4.webm", "Z9N.webm") else None
        return value

    (source / "video_raw/Z9N.webm").write_bytes(b"copy" if kind == "byte" else b"unique")
    out = tmp_path / "derived/sn-003"
    api().inventory(source, out, decoder=measured, backend="synthetic")
    result = api().analyze(out)
    assert ["A4.webm", "Z9N.webm"] in result["test_signer_links"]
    assert result["gate"] == "pending_decision"
    with (out / "suspects.csv").open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    assert any(r["link_type"] == kind and r["protocol_priority"] == "True" for r in records)


def test_f10_equal_surplus_and_copies_is_unexplained(source: Path, tmp_path: Path) -> None:
    from ml.audit.analysis import summarize

    out = inventory(source, tmp_path)
    run, rows, meta = api().load_complete(out)

    # A tiny inventory with a synthetic published count keeps this oracle small.
    # Pad the reported count through a list double; do not create thousands of artifacts.
    class PublishedSizedRows(list[dict[str, Any]]):
        def __len__(self) -> int:
            return 10516

    summary = summarize(meta, PublishedSizedRows(rows), run)
    surplus = sum(len(g) - 1 for g in summary["byte_duplicate_groups"])
    assert summary["published_discrepancy"]["difference"] == surplus == 1
    assert summary["published_discrepancy"]["status"] == "unexplained"


def test_f10_digest_rejects_same_length_record_mutation(source: Path, tmp_path: Path) -> None:
    out = inventory(source, tmp_path)
    path = out / "inventory.json"
    content = path.read_bytes()
    changed = content.replace(b'"hello"', b'"jello"')
    assert len(changed) == len(content) and changed != content
    path.write_bytes(changed)
    with pytest.raises(ValueError, match="modified"):
        api().load_complete(out)


def test_f5_change_earlier_file_before_publish(source: Path, tmp_path: Path) -> None:
    def later(path: Path) -> dict[str, Any]:
        if path.name == "Z9N.webm":
            (source / "video_raw/A1.mp4").write_bytes(b"changed during later decode")
        return decoder(path)

    out = tmp_path / "derived/sn-003"
    api().inventory(source, out, decoder=later, backend="synthetic")
    assert api().load_complete(out)[1][0]["decode_status"] == "source_changed_during_audit"


def test_f8_stale_summary_cannot_supply_removed_pair(source: Path, tmp_path: Path) -> None:
    out = inventory(source, tmp_path)
    api().analyze(out)
    (source / "video_raw/A4.webm").unlink()
    api().inventory(source, out, decoder=decoder, backend="synthetic")
    selected = api().sample(out, tmp_path / "plan/sn-003-evidence/new.md")
    assert "A4.webm" not in selected


def test_f11_decoder_boundaries_and_csv(source: Path, tmp_path: Path) -> None:
    class FailingOpen(CV):
        def VideoCapture(self, path: str) -> Any:
            raise RuntimeError("invented open error")

    assert api().decode_video(Path("invented"), cv=FailingOpen(8))["decode_status"] == "open_error"

    def failing_hash(frame: Any) -> str:
        raise RuntimeError("invented hash error")

    result = api().decode_video(Path("invented"), cv=CV(8), hasher=failing_hash)
    assert result["frames_decoded"] == 8
    assert result["signature_status"] == "incomplete"
    assert result["signature_indices"] == []
    assert result["signature_indices_expected"] == [2, 4, 6]
    out = inventory(source, tmp_path)
    assert b"\r\r\n" not in (out / "inventory.csv").read_bytes()
