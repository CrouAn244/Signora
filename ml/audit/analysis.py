"""Conservative pair candidates and protocol impact without modifying the source split."""

import math
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable
from itertools import combinations
from typing import Any

from ml.audit.metadata import SPLITS
from ml.audit.storage import CONFIG


def number(value: Any) -> float | None:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


type ParsedSignature = tuple[int | None, list[int | None]]


def parse_signatures(rows: list[dict[str, Any]]) -> dict[str, ParsedSignature]:
    parsed: dict[str, ParsedSignature] = {}
    for row in rows:
        duration = number(row.get("duration_estimate"))
        hashes = row.get("dhash")
        values: list[int | None] = (
            [int(h, 16) if re.fullmatch(r"[0-9a-fA-F]{16}", str(h)) else None for h in hashes]
            if isinstance(hashes, list) and len(hashes) == 3
            else [None] * 3
        )
        parsed[row["relative_path"]] = (
            round(duration * 1000) if duration is not None and duration > 0 else None,
            values,
        )
    return parsed


def visual_candidates(
    rows: list[dict[str, Any]], *, pair_sink: Callable[[dict[str, Any]], None] | None = None
) -> dict[str, Any]:
    return _visual_candidates(rows, parse_signatures(rows), pair_sink=pair_sink)


def _visual_candidates(
    rows: list[dict[str, Any]],
    parsed: dict[str, ParsedSignature],
    *,
    pair_sink: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    eligible = []
    missing = []
    low_variation = []
    for row in rows:
        duration, hashes = parsed[row["relative_path"]]
        values = [value for value in hashes if value is not None]
        if (
            row.get("checksum_status") == "stale"
            or ("sha256" in row and not re.fullmatch(r"[a-f0-9]{64}", row["sha256"]))
            or duration is None
            or len(values) != 3
        ):
            missing.append(row["relative_path"])
            continue
        if len(set(values)) == 1 or any(value.bit_count() in (0, 64) for value in values):
            low_variation.append(row["relative_path"])
            continue
        eligible.append((duration, row["relative_path"], values))
    eligible.sort()
    pairs = []
    compared = 0
    candidate_count = 0
    buckets: dict[tuple[int, int, int], list[tuple[int, int]]] = defaultdict(list)
    # Seven disjoint bands cover all 64 bits. With <=6 changed bits, one band is unchanged.
    bands = [(offset, 9 if offset < 54 else 10) for offset in range(0, 63, 9)]
    for i, (duration, name, values) in enumerate(eligible):
        windows = []
        for position, value in enumerate(values):
            windows.append(
                [
                    (
                        bucket,
                        bisect_left(
                            bucket, (duration - round(CONFIG["duration_window"] * 1000), -1)
                        ),
                    )
                    for band, (offset, width) in enumerate(bands)
                    for bucket in [
                        buckets[(position, band, (value >> offset) & ((1 << width) - 1))]
                    ]
                ]
            )
        # Start with the smallest union. Test membership in the other two unions
        # by their band keys, avoiding materializing a dense introductory frame bucket.
        first = min(range(3), key=lambda p: sum(len(b) - start for b, start in windows[p]))
        candidates: set[int] = set()
        for bucket, start in windows[first]:
            candidates.update(j for _, j in bucket[start:])
        for j in sorted(candidates):
            other_duration, other_name, other_values = eligible[j]
            if not all(
                any(
                    ((values[p] ^ other_values[p]) >> offset) & ((1 << width) - 1) == 0
                    for offset, width in bands
                )
                for p in range(3)
                if p != first
            ):
                continue
            compared += 1
            distances = [
                (left ^ right).bit_count() for left, right in zip(other_values, values, strict=True)
            ]
            if max(distances) <= CONFIG["hamming"]:
                pair = dict(
                    left=other_name,
                    right=name,
                    distances=distances,
                    duration_delta=(duration - other_duration) / 1000,
                    status="unreviewed_candidate",
                    reason="ordered_dhash_duration",
                    link_type="dhash",
                )
                candidate_count += 1
                if pair_sink:
                    pair_sink(pair)
                else:
                    pairs.append(pair)
        for position, value in enumerate(values):
            for band, (offset, width) in enumerate(bands):
                buckets[(position, band, (value >> offset) & ((1 << width) - 1))].append(
                    (duration, i)
                )
    return dict(
        pairs=pairs,
        eligible_files=len(eligible),
        compared_pairs=compared,
        candidate_pairs=candidate_count,
        missing_signature_or_duration=sorted(missing),
        low_variation=sorted(low_variation),
        limitations=["crop", "rotation", "mirror", "trim", "speed_change", "quantile_shift"],
    )


def benchmark_impact(rows: list[dict[str, Any]]) -> dict[str, Any]:
    baseline: dict[str, Counter[str]] = defaultdict(Counter)
    eligible: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        split = row["row_partition"]
        if split in SPLITS:
            baseline[row["meaning"]][split] += 1
            if row["technical_eligible"]:
                eligible[row["meaning"]][split] += 1

    def d5(counts: Counter[str]) -> bool:
        return counts["train"] >= 6 and counts["val"] >= 2 and counts["test"] >= 2

    before = {label for label, counts in baseline.items() if d5(counts)}
    after = {label for label, counts in eligible.items() if d5(counts)}
    status: dict[str, Any] = {}
    for label, counts in sorted(baseline.items()):
        status[label] = {}
        for split in SPLITS:
            reasons = Counter(
                r.get("pending_reason", "technical_or_metadata")
                for r in rows
                if r["meaning"] == label
                and r["row_partition"] == split
                and not r["technical_eligible"]
            )
            status[label][split] = dict(
                baseline=counts[split],
                passed=eligible[label][split],
                pending=counts[split] - eligible[label][split],
                reasons=dict(reasons),
            )
    return dict(
        split_status={
            split: dict(
                baseline=sum(c[split] for c in baseline.values()),
                passed=sum(c[split] for c in eligible.values()),
                pending=sum(c[split] for c in baseline.values())
                - sum(c[split] for c in eligible.values()),
            )
            for split in SPLITS
        },
        split_class_status=status,
        zero_sample_splits=[
            dict(meaning=label, split=split)
            for label, counts in sorted(baseline.items())
            for split in SPLITS
            if counts[split] and not eligible[label][split]
        ],
        baseline_d5_classes=len(before),
        eligible_d5_classes=len(after),
        d5_lost=sorted(before - after),
        zero_sample_classes=sorted(label for label in baseline if not eligible[label]),
        baseline={label: dict(counts) for label, counts in sorted(baseline.items())},
        hypothetical_eligible={label: dict(eligible[label]) for label in sorted(baseline)},
    )


def summarize(
    meta: dict[str, Any],
    rows: list[dict[str, Any]],
    run: dict[str, Any],
    *,
    pair_sink: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    benchmark = meta["benchmark"]
    signers = {
        split: {row["Signer"] for row in benchmark if row["split"] == split} for split in SPLITS
    }
    classes = {
        split: {row["Meaning"] for row in benchmark if row["split"] == split} for split in SPLITS
    }
    clips = {split: sum(row["split"] == split for row in benchmark) for split in SPLITS}
    overlaps = {f"{a}_{b}": len(signers[a] & signers[b]) for a, b in combinations(SPLITS, 2)}
    file_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    byte_groups: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        file_rows[row["video_id"]].append(row)
        if row.get("checksum_status") != "stale" and re.fullmatch(
            r"[a-f0-9]{64}", row.get("sha256", "")
        ):
            byte_groups[row["sha256"]].append(row["relative_path"])
    duplicates = sorted(sorted(group) for group in byte_groups.values() if len(group) > 1)
    by_name = {row["relative_path"]: row for row in rows}
    test_signer_links: list[list[str]] = []
    linked_names: set[str] = set()
    visual_names: set[str] = set()
    protocol_pair_count = 0
    test_signer_groups = []
    representative_visual_pairs: list[dict[str, Any]] = []
    ordinary_written = 0
    pairs_written = 0
    truncated = False

    def is_test(name: str) -> bool:
        r = by_name[name]
        return bool(
            set(meta.get("signer_evidence", {}).get(r["video_id"], [r.get("signer")]))
            & set(meta["test_signers"])
        )

    for group in duplicates:
        test_members = [n for n in group if is_test(n)]
        if test_members:
            test_signer_groups.append(
                dict(members=group, test_members=test_members, link_type="byte")
            )
            linked_names.update(group)
            # A star documents every member without expanding all pairs; retain the full group.
            anchor = test_members[0]
            test_signer_links.extend(sorted([anchor, n]) for n in group if n != anchor)

    def emit(pair: dict[str, Any]) -> None:
        nonlocal protocol_pair_count, ordinary_written, pairs_written, truncated
        visual_names.update((pair["left"], pair["right"]))
        protocol = is_test(pair["left"]) or is_test(pair["right"])
        pair["protocol_priority"] = protocol
        pair["source_evidence"] = (
            "signer IDs from both source CSVs" if protocol else "no source identity confirmed"
        )
        if len(representative_visual_pairs) < 12:
            representative_visual_pairs.append(pair)
        if protocol:
            protocol_pair_count += 1
            linked_names.update((pair["left"], pair["right"]))
            if len(test_signer_links) < 100:
                test_signer_links.append(sorted([pair["left"], pair["right"]]))
        priority = protocol or any(
            by_name[n].get("metadata_status") != "labelled"
            or by_name[n].get("row_partition") in ("excluded", "unknown")
            for n in (pair["left"], pair["right"])
        )
        if priority or ordinary_written < CONFIG["max_pairs_written"]:
            ordinary_written += int(not priority)
            pairs_written += 1
            if pair_sink:
                pair_sink(pair)
        else:
            truncated = True

    parsed = parse_signatures(rows)
    visual = _visual_candidates(rows, parsed, pair_sink=emit)
    excluded = set(visual["low_variation"] + visual["missing_signature_or_duration"])
    test_names = {r["relative_path"] for r in rows if is_test(r["relative_path"])}
    excluded_partners: set[str] = set()
    partial_pairs = 0
    partial_compared = 0
    uncomparable: list[list[str]] = []
    # Parse once, then bisect either all partners (excluded test endpoint) or
    # excluded partners (eligible test endpoint). Main-path pairs cannot recur.
    usable = {
        name: [
            (position, value)
            for position, value in enumerate(values)
            if value is not None and value.bit_count() not in (0, 64)
        ]
        if by_name[name].get("checksum_status") != "stale"
        else []
        for name, (_, values) in parsed.items()
    }
    indexed = sorted(
        (duration, name) for name, (duration, _) in parsed.items() if duration is not None
    )
    excluded_index = [(duration, name) for duration, name in indexed if name in excluded]
    all_durations = [duration for duration, _ in indexed]
    excluded_durations = [duration for duration, _ in excluded_index]
    window = round(CONFIG["duration_window"] * 1000)
    threshold = CONFIG["hamming"]
    # Unknown duration still blocks verification, as before; no window can be
    # established and these files cannot become visual candidates.
    for name in excluded:
        if parsed[name][0] is None and test_names - {name}:
            excluded_partners.add(name)
    if any(parsed[name][0] is None for name in test_names):
        excluded_partners.update(name for name in excluded if test_names - {name})
    for test_name in sorted(test_names):
        duration = parsed[test_name][0]
        if duration is None:
            continue
        partners, durations = (
            (indexed, all_durations)
            if test_name in excluded
            else (excluded_index, excluded_durations)
        )
        start = bisect_left(durations, duration - window)
        stop = bisect_right(durations, duration + window)
        left_values = usable[test_name]
        for index in range(start, stop):
            other_duration, name = partners[index]
            # Sorted filename keys give each test/test pair exactly one owner.
            if name == test_name or (name in test_names and name < test_name):
                continue
            if name in excluded:
                excluded_partners.add(name)
            if test_name in excluded:
                excluded_partners.add(test_name)
            right_values = parsed[name][1]
            right_usable = usable[name]
            distances = []
            for position, a in left_values:
                b = right_values[position]
                if b is None or (position, b) not in right_usable:
                    continue
                distance = (a ^ b).bit_count()
                distances.append(distance)
                if distance > threshold:
                    break
            if not distances:
                uncomparable.append(sorted([name, test_name]))
                continue
            partial_compared += 1
            if distances[-1] > threshold:
                continue
            partial_pairs += 1
            emit(
                dict(
                    left=min(name, test_name),
                    right=max(name, test_name),
                    distances=distances,
                    duration_delta=abs(duration - other_duration) / 1000,
                    status="unreviewed_candidate",
                    reason="partial_signature",
                    link_type="dhash",
                )
            )
    visual.update(
        truncated=truncated,
        pairs_written=pairs_written,
        partial_compared_pairs=partial_compared,
        partial_candidate_pairs=partial_pairs,
        partial_uncomparable_pairs=len(uncomparable),
        partial_uncomparable=sorted(uncomparable),
    )
    impact_rows = []
    for row in benchmark:
        matching = file_rows.get(row["ID_video"], [])
        pending_reasons = []
        if len(matching) != 1:
            pending_reasons.append("missing_file" if not matching else "duplicate_stem")
        for matched_row in matching:
            if matched_row["decode_status"] != "expected_stop":
                pending_reasons.append(matched_row["decode_status"])
            if matched_row["metadata_status"] != "labelled":
                pending_reasons.append(matched_row["metadata_status"])
            if matched_row["relative_path"] in linked_names:
                pending_reasons.append("protocol_link")
        pending_reasons.extend(
            i["code"] for i in meta["issues"] if i.get("video_id") == row["ID_video"]
        )
        good = (
            len(matching) == 1
            and matching[0]["decode_status"] == "expected_stop"
            and matching[0]["metadata_status"] == "labelled"
            and not any(i.get("video_id") == row["ID_video"] for i in meta["issues"])
            and matching[0]["relative_path"] not in linked_names
        )
        impact_rows.append(
            dict(
                meaning=row["Meaning"],
                row_partition=row["split"],
                technical_eligible=good,
                pending_reason=",".join(sorted(set(pending_reasons))),
            )
        )
    impact = benchmark_impact(impact_rows)
    common_classes = set.intersection(*classes.values())
    calculated = dict(
        train_test_signer_overlap=overlaps["train_test"],
        train_val_signer_overlap=overlaps["train_val"],
        val_test_signer_overlap=overlaps["val_test"],
        duplicate_video_ids=meta["duplicate_ids"],
        classes_present_in_all_three_splits=len(common_classes),
    )
    mismatches: list[dict[str, Any]] = []
    unchecked = []
    check_groups: dict[str, list[Any]] = defaultdict(list)
    for check in meta["validation_checks"]:
        check_groups[check["check"]].append(check.get("value"))
    for name in sorted(set(calculated) | set(check_groups)):
        values = check_groups[name]
        if name not in calculated:
            unchecked.append(name)
            mismatches.append(dict(check=name, problem="unknown"))
        elif len(values) != 1:
            mismatches.append(
                dict(
                    check=name,
                    problem="missing" if not values else "duplicate",
                    actual=calculated[name],
                )
            )
        elif number(values[0]) != calculated[name]:
            mismatches.append(
                dict(check=name, problem="mismatch", published=values[0], actual=calculated[name])
            )
    audit_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in meta["class_audit"]:
        audit_groups[row["Meaning"]].append(row)
    source_classes = {row["Meaning"] for row in meta["all_rows"]}
    checked_classes = 0
    for label in sorted(source_classes | set(audit_groups)):
        audit_rows = audit_groups[label]
        if label not in source_classes:
            mismatches.append(dict(check="class_split_audit", meaning=label, problem="unexpected"))
        if len(audit_rows) != 1:
            mismatches.append(
                dict(
                    check="class_split_audit",
                    meaning=label,
                    problem="missing" if not audit_rows else "duplicate",
                )
            )
        if label not in source_classes or len(audit_rows) != 1:
            continue
        checked_classes += 1
        row = audit_rows[0]
        grouped = [item for item in benchmark if item["Meaning"] == label]
        all_grouped = [item for item in meta["all_rows"] if item["Meaning"] == label]
        actual = dict(
            videos=len(all_grouped),
            signers=len({item["Signer"] for item in all_grouped}),
            **{split: sum(item["split"] == split for item in grouped) for split in SPLITS},
        )
        for key, value in actual.items():
            if number(row[key]) != value:
                mismatches.append(
                    dict(
                        check="class_split_audit",
                        meaning=label,
                        field=key,
                        published=row[key],
                        actual=value,
                    )
                )
    summary_actual = dict(
        input_videos=len(meta["all_rows"]),
        classes=len({r["Meaning"] for r in meta["all_rows"]}),
        signers=len({r["Signer"] for r in meta["all_rows"]}),
        retained_classes=len(set.union(*classes.values())),
        retained_videos=len(benchmark),
        excluded_videos=sum(r["split_signer_independent"] == "excluded" for r in meta["all_rows"]),
    )
    for key, value in summary_actual.items():
        if number(meta["source_summary"].get(key)) != value:
            mismatches.append(
                dict(
                    check="split_summary",
                    field=key,
                    actual=value,
                    published=meta["source_summary"].get(key),
                )
            )
    for split, published in meta["source_summary"].get("splits", {}).items():
        actual_split = {
            "videos": clips.get(split, 0),
            "signers": len(signers.get(split, set())),
            "classes": len(classes.get(split, set())),
        }
        if isinstance(published, dict):
            for key, expected in published.items():
                if key in actual_split and number(expected) != actual_split[key]:
                    mismatches.append(
                        dict(
                            check="split_summary.splits",
                            split=split,
                            field=key,
                            published=expected,
                            actual=actual_split[key],
                        )
                    )
        elif number(published) != clips.get(split):
            mismatches.append(
                dict(
                    check="split_summary.splits",
                    split=split,
                    published=published,
                    actual=clips.get(split),
                )
            )
    d6: dict[str, Counter[str]] = defaultdict(Counter)
    for record in meta["records"].values():
        if record["row_partition"] == "excluded":
            d6[record["meaning"]][record["signer_partition"]] += 1
    stages: dict[str, Any] = {}

    def empty_stage() -> dict[str, int]:
        return dict(
            source_rows=0,
            matched_files=0,
            technical_passed=0,
            train_val_candidates=0,
            test_or_unknown=0,
        )

    for source_row in meta["all_rows"]:
        if source_row["split_signer_independent"] != "excluded":
            continue
        stage = stages.setdefault(
            source_row["Meaning"],
            dict(
                source_rows=0,
                matched_files=0,
                technical_passed=0,
                train_val_candidates=0,
                test_or_unknown=0,
                by_signer_partition={s: empty_stage() for s in (*SPLITS, "unknown")},
            ),
        )
        record = meta["records"].get(source_row["ID_video"], {})
        partition = record.get("signer_partition", "unknown")
        partition = partition if partition in SPLITS else "unknown"
        part = stage["by_signer_partition"][partition]
        stage["source_rows"] += 1
        part["source_rows"] += 1
        matches = file_rows.get(source_row["ID_video"], [])
        if len(matches) != 1 or matches[0]["metadata_status"] != "labelled":
            continue
        stage["matched_files"] += 1
        part["matched_files"] += 1
        r = matches[0]
        passed = r["decode_status"] == "expected_stop" and not any(
            i.get("video_id") == r["video_id"] for i in meta["issues"]
        )
        stage["technical_passed"] += int(passed)
        part["technical_passed"] += int(passed)
        stage["train_val_candidates"] += int(
            passed
            and r["signer_partition"] in ("train", "val")
            and r["relative_path"] not in linked_names
            and not is_test(r["relative_path"])
        )
        stage["test_or_unknown"] += int(r["signer_partition"] not in ("train", "val"))
        part["train_val_candidates"] += int(
            passed
            and partition in ("train", "val")
            and r["relative_path"] not in linked_names
            and not is_test(r["relative_path"])
        )
        part["test_or_unknown"] += int(partition not in ("train", "val"))
    reference = CONFIG["reference"]
    reference_mismatches = []
    for reference_group, actual_counts in [
        ("clips", clips),
        ("signers", {s: len(v) for s, v in signers.items()}),
    ]:
        for split in SPLITS:
            if actual_counts[split] != reference[reference_group][split]:
                reference_mismatches.append(
                    dict(
                        check=reference_group,
                        split=split,
                        actual=actual_counts[split],
                        expected=reference[reference_group][split],
                    )
                )
    for split in SPLITS:
        if len(classes[split]) != reference["classes"]:
            reference_mismatches.append(
                dict(
                    check="classes",
                    split=split,
                    actual=len(classes[split]),
                    expected=reference["classes"],
                )
            )
    for name, observed_count, expected in [
        ("common_classes", len(common_classes), reference["classes"]),
        ("d5_classes", impact["baseline_d5_classes"], reference["d5_classes"]),
    ]:
        if observed_count != expected:
            reference_mismatches.append(dict(check=name, actual=observed_count, expected=expected))
    for name, observed_overlap in overlaps.items():
        if observed_overlap:
            reference_mismatches.append(dict(check=name, actual=observed_overlap, expected=0))
    incomplete_test_files = sorted(
        r["relative_path"]
        for r in rows
        if is_test(r["relative_path"])
        and (
            not re.fullmatch(r"[a-f0-9]{64}", r.get("sha256", ""))
            or r["relative_path"] in visual["low_variation"]
            or r["relative_path"] in visual["missing_signature_or_duration"]
        )
    )
    pending = (
        bool(
            meta["issues"]
            or mismatches
            or reference_mismatches
            or linked_names
            or incomplete_test_files
            or excluded_partners
            or run.get("consistent") is False
            or any(r.get("checksum_status") == "stale" for r in rows)
            or run["missing_video_ids"]
        )
        or any(not r["technical_eligible"] for r in impact_rows)
        or len(common_classes) != len(set.union(*classes.values()))
    )
    return dict(
        gate="pending_decision" if pending else "technical_checks_pass_manual_review_pending",
        reference_mismatches=reference_mismatches,
        test_signer_verification=dict(
            status="incomplete"
            if incomplete_test_files
            else "partial"
            if excluded_partners
            else "covered_by_initial_checks",
            incomplete_files=incomplete_test_files,
            excluded_partner_files=sorted(excluded_partners),
            excluded_partner_count=len(excluded_partners),
        ),
        metadata_status=dict(Counter(r["metadata_status"] for r in rows)),
        test_signer_groups=test_signer_groups,
        linked_names=sorted(linked_names),
        visual_names=sorted(visual_names),
        protocol_visual_pair_count=protocol_pair_count,
        representative_visual_pairs=representative_visual_pairs,
        test_signer_links_scope=(
            "byte-group spanning stars plus at most 100 visual examples; "
            "full visual pairs in suspects.csv"
        ),
        d6_stages=stages,
        baseline=dict(
            clips=clips,
            signer_counts={s: len(v) for s, v in signers.items()},
            signer_overlaps=overlaps,
            classes={s: len(v) for s, v in classes.items()},
            common_classes=len(common_classes),
            d5_classes=impact["baseline_d5_classes"],
        ),
        impact=impact,
        metadata_issues=meta["issues"],
        validation_mismatches=mismatches,
        class_audit_coverage=dict(checked=checked_classes, total=len(source_classes)),
        unchecked_validation_checks=unchecked,
        byte_duplicate_groups=duplicates,
        visual=visual,
        test_signer_links=test_signer_links,
        d6={k: dict(v) for k, v in sorted(d6.items())},
        unlabelled_files=sum(r["metadata_status"] == "missing_row" for r in rows),
        excluded_rows=summary_actual["excluded_videos"],
        total_files=len(rows),
        missing_video_ids=run["missing_video_ids"],
        extensions=dict(Counter(r["extension"] for r in rows)),
        prefixes=dict(
            Counter(
                match[0] if (match := re.match(r"[A-Za-z]+", r["video_id"])) else "unknown"
                for r in rows
            )
        ),
        suffixes=dict(
            Counter(
                r["video_id"][-1] if r["video_id"].endswith(("B", "N", "T")) else "none"
                for r in rows
            )
        ),
        decode_status=dict(Counter(r["decode_status"] for r in rows)),
        orientation=dict(Counter(str(r["orientation"]) for r in rows)),
        coverage={
            key: sum(r.get(key) is not None and r.get(key) not in ("unknown", "") for r in rows)
            for key in (
                "sha256",
                "fps",
                "duration_estimate",
                "dhash",
                "orientation",
                "frames_metadata",
                "frames_decoded",
                "width",
                "height",
                "codec",
                "auto_rotation",
            )
        },
        published_discrepancy=dict(
            observed_files=len(rows),
            published_reference=10515,
            difference=len(rows) - 10515,
            status="unexplained",
            reason=(
                "source version/catalogue evidence unavailable; "
                "counts and duplicates are hypotheses"
            ),
        ),
        expected_reference=dict(
            files=10553,
            clips=dict(train=2344, val=1021, test=887),
            signers=dict(train=25, val=13, test=12),
            classes=447,
            d5_classes=94,
        ),
        learning_policy=(
            "SI447-test signers and unknown signers excluded from all "
            "learning/selection in evaluation and app_demo"
        ),
        manual_review="NOT VERIFIED",
    )
