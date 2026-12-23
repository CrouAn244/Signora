"""R4 pair coverage and throughput with synthetic signatures only."""

import json
import random
import time
from pathlib import Path
from typing import Any

import pytest
from test_viesign import api, inventory

from ml.audit.storage import CONFIG, digest, write_json


@pytest.mark.parametrize("damaged", ["A3", "Z9N"])
def test_partial_role_reversal(source: Path, tmp_path: Path, damaged: str) -> None:
    out = inventory(source, tmp_path)
    run, rows, meta = api().load_complete(out)
    selected = [r for r in rows if r["video_id"] in ("A3", "Z9N")]
    for r in selected:
        r["dhash"] = ["aaaaaaaaaaaaaaaa", "5555555555555555", "123456789abcdef0"]
        r["duration_estimate"] = 0.6 if r["video_id"] == "A3" else 1.1
        if r["video_id"] == damaged:
            r["dhash"][2] = "0000000000000000"
    written: list[dict[str, Any]] = []
    result = api().summarize(meta, selected, run, pair_sink=written.append)
    assert [(p["left"], p["right"]) for p in written] == [("A3.mp4", "Z9N.webm")]
    assert written[0]["reason"] == "partial_signature"
    assert written[0]["distances"] == [0, 0]
    assert result["visual"]["partial_compared_pairs"] == 1
    assert result["visual"]["partial_candidate_pairs"] == 1
    assert result["visual"]["partial_uncomparable_pairs"] == 0
    assert result["gate"] == "pending_decision"
    selected[1]["duration_estimate"] = 1.101
    assert api().summarize(meta, selected, run)["visual"]["partial_compared_pairs"] == 0


def test_partial_counts_and_common_positions(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = inventory(source, tmp_path)
    run, rows, meta = api().load_complete(out)
    selected = [r for r in rows if r["video_id"] in ("A3", "A4", "Z9N")]
    # A3/A4 both carry a test signer. No common usable position for A4/Z9N.
    hashes = {
        "A3": ["aaaaaaaaaaaaaaaa", "5555555555555555", "0000000000000000"],
        "A4": ["aaaaaaaaaaaaaaaa", "0000000000000000", "0000000000000000"],
        "Z9N": ["0000000000000000", "5555555555555555", "0000000000000000"],
    }
    for r in selected:
        r["dhash"] = hashes[r["video_id"]]
    monkeypatch.setitem(CONFIG, "max_pairs_written", 0)
    written: list[dict[str, Any]] = []
    result = api().summarize(meta, selected, run, pair_sink=written.append)
    visual = result["visual"]
    assert visual["partial_compared_pairs"] == 2
    assert visual["partial_candidate_pairs"] == 2
    assert visual["partial_uncomparable_pairs"] == 1
    assert visual["partial_uncomparable"] == [["A4.webm", "Z9N.webm"]]
    assert len(written) == 2  # Keep every priority pair, deduplicate test/test.
    assert len({(p["left"], p["right"]) for p in written}) == 2
    # A failed position must reject even when the other common position matches.
    selected[2]["dhash"] = ["5555555555555555", "5555555555555555", "0" * 16]
    result = api().summarize(meta, selected, run)
    assert result["visual"]["partial_compared_pairs"] == 3
    assert result["visual"]["partial_candidate_pairs"] == 1


def test_partial_dense_analyze_performance(source: Path, tmp_path: Path) -> None:
    out = inventory(source, tmp_path)
    run, measured, _ = api().load_complete(out)
    rng = random.Random(321)
    rows = []
    for i in range(10553):
        value = f"{rng.getrandbits(64):016x}"
        rows.append(
            dict(
                measured[0],
                relative_path=f"synthetic-{i:05}.mp4",
                video_id=f"synthetic-{i:05}",
                signer="s3" if i < 887 else "s1",
                sha256=f"{i:064x}",
                dhash=[value] * 3,
            )
        )
    write_json(out / "inventory.json", rows)
    run.update(
        expected=len(rows), processed=len(rows), inventory_digest=digest(out / "inventory.json")
    )
    write_json(out / "run.json", run)
    start = time.perf_counter()
    summary = api().analyze(out)
    elapsed = time.perf_counter() - start
    # This record survives an assertion failure, so red and green are measurable.
    (tmp_path / "partial-timing.json").write_text(
        json.dumps(dict(seconds=elapsed, visual=summary["visual"])), encoding="utf-8"
    )
    assert elapsed < 10, elapsed
    assert summary["visual"]["partial_compared_pairs"] == 887 * (10553 - 887) + 887 * 886 // 2
    assert summary["visual"]["partial_candidate_pairs"] == 0
    assert summary["visual"]["partial_uncomparable_pairs"] == 0
