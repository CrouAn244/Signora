"""R3 production regressions, using invented bytes and signatures only."""

import json
import random
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from test_viesign import api, decoder, inventory, row

from ml.audit.storage import CONFIG, digest, write_json


def test_n1_overlap_generation_and_cleanup(source: Path, tmp_path: Path) -> None:
    out = tmp_path / "derived/sn-003"
    attempted: list[bool] = []

    def overlapping(path: Path) -> dict[str, Any]:
        if not attempted:
            attempted.append(True)
            with pytest.raises(ValueError, match=r"inventory\.lock"):
                api().inventory(source, out, decoder=decoder, backend="B")
        return decoder(path)

    api().inventory(source, out, decoder=overlapping, backend="A")
    assert not (out / "inventory.lock").exists()
    header = json.loads((out / "checkpoint.json").read_text())
    entries = [json.loads(s) for s in (out / "checkpoint.jsonl").read_text().splitlines()]
    assert all(e["generation"] == header["generation"] for e in entries)
    entries[0]["generation"] = "foreign"
    (out / "checkpoint.jsonl").write_text("\n".join(json.dumps(e) for e in entries))
    calls = []

    def tracked(path: Path) -> dict[str, Any]:
        calls.append(path.name)
        return decoder(path)

    api().inventory(source, out, decoder=tracked, backend="A")
    assert calls == ["A1.mp4"]
    with pytest.raises(ValueError, match="expected one metadata file"):
        api().inventory(source / "absent", out, decoder=decoder)
    assert not (out / "inventory.lock").exists()


def test_n3_stale_sha_not_published(source: Path, tmp_path: Path) -> None:
    def changing(path: Path) -> dict[str, Any]:
        if path.name == "Z9N.webm":
            (source / "video_raw/A4.webm").write_bytes(b"changed synthetic")
        return decoder(path)

    out = tmp_path / "derived/sn-003"
    api().inventory(source, out, decoder=changing)
    run, rows, _ = api().load_complete(out)
    stale = next(r for r in rows if r["video_id"] == "A4")
    assert stale["checksum_status"] == "stale"
    assert stale["sha256"] == "" and len(stale["diagnostic_sha256"]) == 64
    assert run["consistent"] is False and run["stale_rows"] == 1
    summary = api().analyze(out)
    assert summary["byte_duplicate_groups"] == []
    assert summary["coverage"]["sha256"] == 5
    assert summary["gate"] == "pending_decision"
    assert not (out / "manifest.csv").exists()
    assert summary["manifest_export"] == dict(status="blocked", reason="inconsistent_source")


@pytest.mark.parametrize("damage", ["flat", "missing", "sha", "stale"])
def test_n2_partial_test_partner(source: Path, tmp_path: Path, damage: str) -> None:
    out = inventory(source, tmp_path)
    run, rows, meta = api().load_complete(out)
    for i, r in enumerate(rows):
        rng = random.Random(i)
        r["dhash"] = [f"{rng.getrandbits(64):016x}" for _ in range(3)]
    test = next(r for r in rows if r["video_id"] == "A3")
    partner = next(r for r in rows if r["video_id"] == "Z9N")
    test["dhash"] = ["aaaaaaaaaaaaaaaa", "5555555555555555", "0000000000000001"]
    partner["dhash"] = test["dhash"].copy()
    if damage == "flat":
        partner["dhash"][2] = "0000000000000000"
    elif damage == "missing":
        partner["dhash"] = None
    elif damage == "sha":
        partner["sha256"] = ""
    else:
        partner["checksum_status"] = "stale"
    result = api().summarize(meta, rows, run)
    verification = result["test_signer_verification"]
    assert verification["status"] == "partial"
    assert "Z9N.webm" in verification["excluded_partner_files"]
    assert verification["excluded_partner_count"] >= 1
    assert result["gate"] == "pending_decision"
    if damage in ("flat", "sha"):
        assert ["A3.mp4", "Z9N.webm"] in result["test_signer_links"]
        assert any(
            p["reason"] == "partial_signature" for p in result["representative_visual_pairs"]
        )


def test_n4_millisecond_boundary() -> None:
    hashes = ["aaaaaaaaaaaaaaaa", "5555555555555555", "123456789abcdef0"]
    assert (
        api().visual_candidates([row("a", hashes, 12 / 20), row("b", hashes, 22 / 20)])[
            "candidate_pairs"
        ]
        == 1
    )
    assert (
        api().visual_candidates([row("a", hashes, 0.6), row("b", hashes, 1.101)])["candidate_pairs"]
        == 0
    )


def test_n5_three_position_index_performance(source: Path, tmp_path: Path) -> None:
    rng = random.Random(503)
    rows = [
        row(str(i), ["aaaaaaaaaaaaaaaa", *(f"{rng.getrandbits(64):016x}" for _ in range(2))], 1)
        for i in range(10553)
    ]
    start = time.perf_counter()
    result = api().visual_candidates(rows)
    assert time.perf_counter() - start < 5
    assert result["compared_pairs"] < 10000
    out = inventory(source, tmp_path)
    run, measured, _ = api().load_complete(out)
    template = measured[0]
    expanded = [
        dict(template, **r, video_id=r["relative_path"], sha256=f"{i:064x}")
        for i, r in enumerate(rows)
    ]
    write_json(out / "inventory.json", expanded)
    run.update(
        expected=len(rows), processed=len(rows), inventory_digest=digest(out / "inventory.json")
    )
    write_json(out / "run.json", run)
    start = time.perf_counter()
    summary = api().analyze(out)
    elapsed = time.perf_counter() - start
    assert elapsed < 5, elapsed
    assert summary["visual"]["candidate_pairs"] == 0


def test_n5_output_limit_preserves_protocol(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = inventory(source, tmp_path)
    run, rows, meta = api().load_complete(out)
    for r in rows:
        r["dhash"] = ["aaaaaaaaaaaaaaaa", "5555555555555555", "123456789abcdef0"]
    monkeypatch.setitem(CONFIG, "max_pairs_written", 0)
    written: list[dict[str, Any]] = []
    result = api().summarize(meta, rows, run, pair_sink=written.append)
    assert result["visual"]["candidate_pairs"] == 15
    assert result["visual"]["truncated"] is True
    assert len(written) < 15
    assert sum(p["protocol_priority"] for p in written) == 9
    assert any("Z9N.webm" in (p["left"], p["right"]) for p in written)


def test_f7_split_totals_and_partitioned_stages(source: Path, tmp_path: Path) -> None:
    summary = api().analyze(inventory(source, tmp_path))
    assert summary["impact"]["split_status"]["train"]["baseline"] == 1
    totals = summary["impact"]["split_status"]["train"]
    assert totals["passed"] + totals["pending"] == 1
    parts = summary["d6_stages"]["extra"]["by_signer_partition"]
    assert parts["train"]["source_rows"] == 1
    assert parts["train"]["matched_files"] == 1
    assert parts["val"]["source_rows"] == 0
    assert parts["test"]["technical_passed"] == 1


def test_f5_f9_powershell_reproduction(source: Path, tmp_path: Path) -> None:
    out = inventory(source, tmp_path / "quote ' $ space")
    command = api().load_complete(out)[0]["command_powershell"]
    assert command.startswith("& ") and " -m ml.audit.viesign " in command
    shell = shutil.which("powershell")
    if shell is None:
        pytest.skip("PowerShell unavailable")
    # Exercise PowerShell's own command parsing even where its .NET Parser API is blocked.
    probe = "import sys,json; print(json.dumps(sys.argv[1:]))"
    executable_command = command.replace(" -m ml.audit.viesign ", f" -c '{probe}' ", 1)
    execution = subprocess.run(
        [shell, "-NoProfile", "-Command", executable_command], capture_output=True
    )
    assert execution.returncode == 0, execution.stderr.decode(errors="replace")
    assert json.loads(execution.stdout) == [
        "inventory",
        "--data-root",
        str(source.resolve()),
        "--out",
        str(out.resolve()),
    ]
    script = (
        "$t=$null; $e=$null; [System.Management.Automation.Language.Parser]::ParseInput('"
        + command.replace("'", "''")
        + "',[ref]$t,[ref]$e) > $null; if($e.Count){exit 1}"
    )
    result = subprocess.run([shell, "-NoProfile", "-Command", script], capture_output=True)
    if b"ConstrainedLanguage" in result.stderr:
        pytest.skip("PowerShell parser blocked by ConstrainedLanguage")
    assert result.returncode == 0, result.stderr.decode(errors="replace")
