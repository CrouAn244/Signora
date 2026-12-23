"""R7 publication and analysis-cache regressions, using synthetic inputs only."""

import json
from pathlib import Path
from typing import Any

import pytest
from test_r6 import measured, prepare
from test_viesign import api


@pytest.mark.parametrize("change", ["none", "metadata_changed", "files_added", "files_changed"])
@pytest.mark.parametrize("stage", ["csv", "digest"])
def test_source_changes_during_output(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str, stage: str
) -> None:
    prepare(source, monkeypatch)
    module = api()
    out = tmp_path / "derived/sn-003"

    def mutate() -> None:
        if change == "metadata_changed":
            with (source / "class_split_audit.csv").open("a", encoding="utf-8") as stream:
                stream.write("invented,1,1,0,0,0,excluded\n")
        elif change == "files_added":
            (source / "video_raw/new.mp4").write_bytes(b"invented")
        elif change == "files_changed":
            (source / "video_raw/A1.mp4").write_bytes(b"changed invented bytes")

    original_csv = module.write_csv
    original_digest = module.digest

    def writing(path: Path, *args: Any, **kwargs: Any) -> Any:
        result = original_csv(path, *args, **kwargs)
        if path == out / "inventory.csv" and stage == "csv":
            mutate()
        return result

    def hashing(path: Path) -> str:
        result: str = original_digest(path)
        if path == out / "metadata.json" and stage == "digest":
            mutate()
        return result

    monkeypatch.setattr(module, "write_csv", writing)
    monkeypatch.setattr(module, "digest", hashing)
    run = module.inventory(source, out, decoder=measured, backend="synthetic")
    assert run["consistent"] is (change == "none")
    assert run["source_changes"] == ([] if change == "none" else [change])
    assert json.loads((out / "run.json").read_text(encoding="utf-8")) == run
    assert module.analyze(out)["gate"] == (
        "technical_checks_pass_manual_review_pending" if change == "none" else "pending_decision"
    )


@pytest.mark.parametrize("version", [None, "old-logic"])
def test_sample_reanalyzes_old_summary(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str | None
) -> None:
    prepare(source, monkeypatch)
    # This excluded class was missed by the old gate logic.
    path = source / "class_split_audit.csv"
    path.write_bytes(path.read_bytes().replace(b"extra,2,2,0,0,0,excluded\r\n", b""))
    module = api()
    out = tmp_path / "derived/sn-003"
    module.inventory(source, out, decoder=measured, backend="synthetic")
    summary = module.analyze(out)
    summary["gate"] = "technical_checks_pass_manual_review_pending"
    if version is None:
        summary["audit_identity"].pop("analysis_version", None)
    else:
        summary["audit_identity"]["analysis_version"] = version
    module.write_json(out / "summary.json", summary)
    # Inventory and its schema remain unchanged by the analysis version upgrade.
    inventory_before = (out / "inventory.json").read_bytes()
    run_before = (out / "run.json").read_bytes()
    checklist = tmp_path / "plan/sn-003-evidence/new.md"
    module.sample(out, checklist)
    assert "Protocol gate: pending_decision;" in checklist.read_text(encoding="utf-8")
    updated = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert updated["audit_identity"]["analysis_version"] == module.ANALYSIS_VERSION
    assert updated["gate"] == "pending_decision"
    assert (out / "inventory.json").read_bytes() == inventory_before
    assert (out / "run.json").read_bytes() == run_before
    checklist.write_text(
        checklist.read_text(encoding="utf-8") + "Filled notes.\n", encoding="utf-8"
    )
    filled = checklist.read_bytes()
    module.sample(out, checklist)
    assert checklist.read_bytes() == filled
