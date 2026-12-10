"""Source-specific SI447 joins; row partitions never substitute for signer partitions."""

import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

BENCHMARK = "ISLR_447classes_4252videos.csv"
ALL_ROWS = "ISLR_447_all_rows.csv"
SPLITS = ("train", "val", "test")


def metadata_path(root: Path, name: str) -> Path:
    paths = (
        [root / name]
        if name != "split_summary.json" and (root / name).is_file()
        else sorted(root.rglob(name))
    )
    if len(paths) != 1:
        raise ValueError(f"expected one metadata file: {name}")
    return paths[0]


def read_metadata(root: Path) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    sources: dict[str, Any] = {}

    def issue(code: str, **details: Any) -> None:
        issues.append({"code": code, **details})

    def load(name: str) -> list[dict[str, str]]:
        path = metadata_path(root, name)
        content = path.read_bytes()
        sources[name] = {"size_bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
        return list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline="")))

    benchmark = load(BENCHMARK)
    all_rows = load(ALL_ROWS)
    assignments = load("signer_assignment.csv")
    checks = load("validation_checks.csv")
    class_audit = load("class_split_audit.csv")
    summary_path = metadata_path(root, "split_summary.json")
    content = summary_path.read_bytes()
    sources["split_summary.json"] = {
        "size_bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    }
    source_summary = json.loads(content.decode("utf-8-sig"))

    def index(rows: list[dict[str, str]], source: str) -> dict[str, list[dict[str, str]]]:
        result: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            video_id = row.get("ID_video", "").strip()
            if not video_id:
                issue("empty_id", source=source)
            else:
                result[video_id].append(row)
        for video_id, group in result.items():
            if len(group) != 1:
                issue("duplicate_id", source=source, video_id=video_id, count=len(group))
        return result

    bench_index = index(benchmark, BENCHMARK)
    all_index = index(all_rows, ALL_ROWS)
    signer_splits: dict[str, set[str]] = defaultdict(set)
    for row in benchmark:
        signer_splits[row["Signer"]].add(row["split"])
    for signer, partitions in signer_splits.items():
        if len(partitions) != 1 or not partitions <= set(SPLITS) or not signer:
            issue("signer_overlap_or_invalid", signer=signer, partitions=sorted(partitions))
    test_signers = sorted(signer for signer, splits in signer_splits.items() if "test" in splits)
    test_signers = sorted(
        set(test_signers)
        | {r["Signer"] for r in all_rows if r["split_signer_independent"] == "test"}
    )
    signer_evidence: dict[str, list[str]] = {}
    for video_id in set(all_index) | set(bench_index):
        signer_evidence[video_id] = sorted(
            {
                r["Signer"]
                for r in all_index.get(video_id, []) + bench_index.get(video_id, [])
                if r["Signer"]
            }
        )
    assigned: dict[str, list[str]] = defaultdict(list)
    for row in assignments:
        assigned[row["Signer"]].append(row["benchmark_split"])
    for signer in sorted(set(signer_splits) | set(assigned)):
        actual = signer_splits.get(signer, set())
        expected = assigned.get(signer, [])
        if len(expected) != 1 or set(expected) != (actual or {"not_in_benchmark"}):
            issue("signer_assignment_mismatch", signer=signer)
    retained = {
        key
        for key, group in all_index.items()
        if any(row["split_signer_independent"] in SPLITS for row in group)
    }
    if retained != set(bench_index):
        issue(
            "retained_id_mismatch",
            only_benchmark=sorted(set(bench_index) - retained),
            only_all_rows=sorted(retained - set(bench_index)),
        )
    records: dict[str, Any] = {}
    for video_id, group in all_index.items():
        bench_group = bench_index.get(video_id, [])
        if len(group) != 1 or len(bench_group) > 1:
            issue("ambiguous_join", video_id=video_id)
            continue
        row = group[0]
        partition = row["split_signer_independent"]
        if partition not in (*SPLITS, "excluded"):
            issue("invalid_partition", video_id=video_id)
        if bench_group:
            other = bench_group[0]
            for key, other_key in [
                ("Meaning", "Meaning"),
                ("Signer", "Signer"),
                ("split_signer_independent", "split"),
            ]:
                if row[key] != other[other_key]:
                    issue("cross_csv_mismatch", video_id=video_id, field=key)
        signer = row["Signer"]
        partitions = signer_splits.get(signer, set())
        signer_partition = next(iter(partitions)) if len(partitions) == 1 else "unknown"
        if not row["Meaning"]:
            issue("empty_label", video_id=video_id)
        records[video_id] = dict(
            video_id=video_id,
            meaning=row["Meaning"],
            signer=signer,
            csv_duration=row["Duration (s)"],
            row_partition=partition,
            signer_partition=signer_partition,
            split_1182=row["split"],
            metadata_source=ALL_ROWS,
            split_column="split_signer_independent",
            learning_allowed=(
                partition in ("train", "val")
                and signer_partition == partition
                and signer not in test_signers
                and bool(row["Meaning"])
                and len(bench_group) == 1
                and all(
                    row[k] == bench_group[0][v]
                    for k, v in [
                        ("Signer", "Signer"),
                        ("Meaning", "Meaning"),
                        ("split_signer_independent", "split"),
                    ]
                )
                and not any(i.get("signer") == signer for i in issues)
            ),
        )
    for signer, expected in assigned.items():
        if len(expected) == 1:
            assignment = next(row for row in assignments if row["Signer"] == signer)
            for key, rows in [("all_videos", all_rows), ("benchmark_videos", benchmark)]:
                if assignment[key] != str(sum(row["Signer"] == signer for row in rows)):
                    issue("assignment_count_mismatch", signer=signer, field=key)
    return dict(
        records=records,
        benchmark=benchmark,
        all_rows=all_rows,
        issues=issues,
        sources=sources,
        test_signers=test_signers,
        signer_evidence=signer_evidence,
        all_video_ids=sorted(set(all_index) | set(bench_index)),
        validation_checks=checks,
        class_audit=class_audit,
        source_summary=source_summary,
        duplicate_ids=sum(
            count - 1
            for count in Counter(row["ID_video"] for row in all_rows if row["ID_video"]).values()
        ),
    )
