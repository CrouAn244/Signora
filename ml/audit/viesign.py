"""VieSign local audit. Source files are opened read-only; no split is changed."""

import argparse
import json
import os
import random
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from ml.audit.analysis import benchmark_impact, number, summarize, visual_candidates
from ml.audit.decode import decode_video, load_cv
from ml.audit.metadata import metadata_path, read_metadata
from ml.audit.storage import (
    CONFIG,
    MANIFEST,
    REPO,
    SCHEMA,
    csv_sink,
    digest,
    guard,
    guard_output,
    stable_digest,
    write_csv,
    write_json,
)

__all__ = [
    "analyze",
    "benchmark_impact",
    "decode_video",
    "inventory",
    "load_complete",
    "main",
    "read_metadata",
    "sample",
    "visual_candidates",
]

# Bump whenever analysis or gate logic changes; inventory schema is independent.
ANALYSIS_VERSION = 2


def now() -> str:
    return datetime.now(UTC).isoformat()


MEASUREMENT_TYPES: dict[str, Any] = {
    "decode_status": str,
    "frames_decoded": int,
    "orientation": (str, int, float),
    "dhash": (list, type(None)),
    "fps": (int, float, type(None)),
    "duration_estimate": (int, float, type(None)),
    "backend": str,
    "codec": str,
    "width": (int, type(None)),
    "height": (int, type(None)),
    "frames_metadata": (int, type(None)),
    "auto_rotation": (str, int, float),
    "signature_status": str,
    "signature_indices": list,
}


def empty_measurement() -> dict[str, Any]:
    return dict(
        decode_status="hash_error",
        frames_decoded=0,
        fps=None,
        duration_estimate=None,
        dhash=None,
        orientation="unknown",
        backend="unknown",
        codec="unknown",
        width=None,
        height=None,
        frames_metadata=None,
        auto_rotation="unknown",
        signature_status="incomplete",
        signature_indices=[],
    )


def valid_measurement(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and all(
            key in value and isinstance(value[key], kind) for key, kind in MEASUREMENT_TYPES.items()
        )
        and value["frames_decoded"] >= 0
        and all(isinstance(i, int) and i >= 0 for i in value["signature_indices"])
        and (
            value["dhash"] is None
            or (
                len(value["dhash"]) == 3
                and all(
                    isinstance(h, str) and re.fullmatch(r"[a-fA-F0-9]{16}", h)
                    for h in value["dhash"]
                )
            )
        )
    )


def invalidate_source_row(row: dict[str, Any]) -> None:
    if row.get("checksum_status") != "stale":
        row["diagnostic_sha256"] = row["sha256"]
    row.update(
        decode_status="source_changed_during_audit",
        error_code="source_changed_during_audit",
        learning_allowed=False,
        sha256="",
        checksum_status="stale",
        dhash=None,
    )


def inventory(
    data_root: Path,
    out: Path,
    *,
    decoder: Callable[[Path], dict[str, Any]] | None = None,
    backend: str | None = None,
) -> dict[str, Any]:
    out = guard_output(out, data_root)
    out.mkdir(parents=True, exist_ok=True)
    lock = out / "inventory.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise ValueError(f"inventory.lock exists: {lock}; inspect before removing") from error
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(dict(pid=os.getpid(), started=now()), stream)
        return _inventory(data_root, out, decoder=decoder, backend=backend)
    finally:
        lock.unlink()


def _inventory(
    data_root: Path,
    out: Path,
    *,
    decoder: Callable[[Path], dict[str, Any]] | None,
    backend: str | None,
) -> dict[str, Any]:
    data_root = data_root.resolve()
    if decoder is None:
        cv = load_cv()
        backend = f"opencv:{cv.__version__}:{stable_digest(cv.getBuildInformation())}"
        decoder = decode_video
    metadata = read_metadata(data_root)
    files = sorted(
        (p for p in (data_root / "video_raw").iterdir() if p.suffix.lower() in (".mp4", ".webm")),
        key=lambda p: p.name,
    )
    fingerprints = []
    for path in files:
        size = mtime = None
        try:
            before = path.stat()
            size, mtime = before.st_size, before.st_mtime_ns
            checksum = digest(path)
            after = path.stat()
            error_code = (
                ""
                if (size, mtime) == (after.st_size, after.st_mtime_ns)
                else "source_changed_during_audit"
            )
            if error_code:
                checksum = ""
        except OSError as error:
            checksum, error_code = "", f"hash_read_error:{error.errno}"
        fingerprints.append(
            dict(
                relative_path=path.name,
                sha256=checksum,
                size_bytes=size,
                mtime_ns=mtime,
                hash_error=error_code,
            )
        )
    identity = dict(
        schema=SCHEMA, config=CONFIG, backend=backend, source_metadata=metadata["sources"]
    )
    cache: dict[str, Any] = {}
    reasons = []
    checkpoint = out / "checkpoint.json"
    journal = out / "checkpoint.jsonl"
    if checkpoint.exists():
        try:
            previous = json.loads(checkpoint.read_text(encoding="utf-8"))
            if previous["identity"] != identity:
                reasons.append("schema/config/backend/metadata changed; reprocessing")
            else:
                with journal.open(encoding="utf-8") as stream:
                    for line in stream:
                        try:
                            entry = json.loads(line)
                            if entry.get("generation") != previous["generation"]:
                                reasons.append("foreign journal generation; reprocessing")
                                continue
                            fp = entry["fingerprint"]
                            if (
                                isinstance(fp["relative_path"], str)
                                and isinstance(fp["sha256"], str)
                                and isinstance(fp["size_bytes"], int)
                                and valid_measurement(entry["measurement"])
                            ):
                                cache[fp["relative_path"]] = entry
                            else:
                                cache.pop(fp.get("relative_path"), None)
                                reasons.append("invalid checkpoint record; reprocessing")
                        except (ValueError, KeyError, TypeError):
                            reasons.append("interrupted journal record; reprocessing")
        except (OSError, ValueError, KeyError, TypeError):
            reasons.append("interrupted or invalid checkpoint; reprocessing")
    sha = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    stem_counts = Counter(path.stem for path in files)
    command_args = ["inventory", "--data-root", str(data_root), "--out", str(out)]
    command = (
        '"' + sys.executable + '" -m ml.audit.viesign ' + subprocess.list2cmdline(command_args)
    )
    run = dict(
        identity=identity,
        schema=SCHEMA,
        config=CONFIG,
        backend=backend,
        data_root=str(data_root),
        repository_sha=sha.stdout.strip() or "unknown",
        command=command,
        command_powershell="& '"
        + sys.executable.replace("'", "''")
        + "' -m ml.audit.viesign "
        + " ".join("'" + arg.replace("'", "''") + "'" for arg in command_args),
        python=sys.version,
        started=now(),
        expected=len(files),
        processed=0,
        missing=len(files),
        complete=False,
        sources=metadata["sources"],
        input_digest=stable_digest(fingerprints),
        resume_reasons=reasons,
        missing_video_ids=sorted(set(metadata["all_video_ids"]) - set(stem_counts)),
    )
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "run.json", run, data_root)
    write_json(out / "fingerprints.json", fingerprints, data_root)
    # Start a new journal of reusable measurements; each new batch is appended exactly once.
    generation = uuid4().hex
    write_json(checkpoint, dict(identity=identity, generation=generation), data_root)
    from ml.audit.storage import atomic_text

    atomic_text(journal, "", data_root)
    rows: list[dict[str, Any]] = []
    batch: list[dict[str, Any]] = []
    ambiguous = {
        issue.get("video_id") for issue in metadata["issues"] if issue["code"] == "ambiguous_join"
    }
    for path, fingerprint in zip(files, fingerprints, strict=True):
        old = cache.get(path.name)
        measurement = empty_measurement()
        try:
            before = path.stat()
            if (before.st_size, before.st_mtime_ns) != (
                fingerprint["size_bytes"],
                fingerprint["mtime_ns"],
            ):
                raise ValueError("source_changed_during_audit")
            if old and old["fingerprint"] == fingerprint and fingerprint["sha256"]:
                measurement = dict(old["measurement"])
            elif fingerprint["sha256"]:
                try:
                    measurement.update(decoder(path))
                except Exception as error:
                    measurement.update(
                        decode_status="decode_exception", error_code=type(error).__name__
                    )
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError("source_changed_during_audit")
        except (OSError, ValueError):
            measurement.update(
                decode_status="source_changed_during_audit",
                dhash=None,
                error_code="source_changed_during_audit",
            )
        if not valid_measurement(measurement):
            measurement = empty_measurement()
            measurement.update(
                decode_status="decode_exception", error_code="invalid_decoder_record"
            )
        record = metadata["records"].get(path.stem)
        status = (
            "duplicate_stem"
            if stem_counts[path.stem] > 1
            else "ambiguous_metadata"
            if path.stem in ambiguous
            else "missing_row"
            if record is None
            else "empty_label"
            if not record["meaning"]
            else "labelled"
        )
        row: dict[str, Any] = dict(
            relative_path=path.name,
            video_id=path.stem,
            extension=path.suffix.lower(),
            size_bytes=fingerprint["size_bytes"],
            sha256=fingerprint["sha256"],
            checksum_status="ok" if fingerprint["sha256"] else "missing",
            hash_error=fingerprint["hash_error"],
            metadata_status=status,
            meaning="",
            signer="",
            row_partition="unknown",
            signer_partition="unknown",
            learning_allowed=False,
            metadata_source="",
            split_column="",
            split_1182="",
        )
        if record:
            row.update(record)
        if status != "labelled":
            row["learning_allowed"] = False
        row["signer_evidence"] = metadata["signer_evidence"].get(path.stem, [])
        row.update(measurement)
        flags = []
        fps, duration, csv_duration = (
            number(row.get("fps")),
            number(row.get("duration_estimate")),
            number(row.get("csv_duration")),
        )
        if fps is not None and not CONFIG["fps_min"] <= fps <= CONFIG["fps_max"]:
            flags.append("fps_outside_10_60")
        if (
            duration is not None
            and csv_duration is not None
            and abs(duration - csv_duration) > CONFIG["duration_delta"]
        ):
            flags.append("duration_delta_gt_0.25")
        row.update(flags=flags, record_complete=True)
        rows.append(row)
        if measurement["decode_status"] != "source_changed_during_audit":
            batch.append(
                dict(generation=generation, fingerprint=fingerprint, measurement=measurement)
            )
        if len(rows) == 1 or len(rows) % 100 == 0 or len(rows) == len(files):
            guard(journal, data_root)
            with journal.open("a", encoding="utf-8", newline="") as stream:
                for entry in batch:
                    stream.write(json.dumps(entry, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            batch.clear()
            run.update(processed=len(rows), missing=len(files) - len(rows))
            write_json(out / "run.json", run, data_root)
    # A later decoder call may have changed an earlier input. Recheck cheap stat identities.
    for path, fingerprint, row in zip(files, fingerprints, rows, strict=True):
        try:
            final = path.stat()
            unchanged = (final.st_size, final.st_mtime_ns) == (
                fingerprint["size_bytes"],
                fingerprint["mtime_ns"],
            )
        except OSError:
            unchanged = False
        if not unchanged or row["decode_status"] == "source_changed_during_audit":
            invalidate_source_row(row)
    write_json(out / "inventory.json", rows, data_root)
    write_json(out / "metadata.json", metadata, data_root)
    write_csv(out / "inventory.csv", rows, sorted({key for row in rows for key in row}) or MANIFEST)
    run.update(
        complete=True,
        inventory_digest=digest(out / "inventory.json"),
        metadata_digest=digest(out / "metadata.json"),
        hash_errors=sum(bool(r["hash_error"]) for r in rows),
        decode_backends=sorted({r.get("backend", "unknown") for r in rows}),
    )
    # Recheck after preparing outputs and digests, immediately before publication.
    # An immutable source snapshot is needed to rule out changes during marker write.
    source_changes = []
    for name, original in metadata["sources"].items():
        try:
            current = metadata_path(data_root, name)
            unchanged = digest(current) == original["sha256"]
        except (OSError, ValueError):
            unchanged = False
        if not unchanged and "metadata_changed" not in source_changes:
            source_changes.append("metadata_changed")
    initial_names = {path.name for path in files}
    final_names = {
        path.name
        for path in (data_root / "video_raw").iterdir()
        if path.suffix.lower() in (".mp4", ".webm")
    }
    if final_names - initial_names:
        source_changes.append("files_added")
    if initial_names - final_names:
        source_changes.append("files_removed")
    stale_names = {r["relative_path"] for r in rows if r["checksum_status"] == "stale"}
    for path, fingerprint in zip(files, fingerprints, strict=True):
        try:
            final = path.stat()
            unchanged = (final.st_size, final.st_mtime_ns) == (
                fingerprint["size_bytes"],
                fingerprint["mtime_ns"],
            )
        except OSError:
            unchanged = False
        if not unchanged:
            stale_names.add(path.name)
            if path.name in final_names and "files_changed" not in source_changes:
                source_changes.append("files_changed")
    run.update(
        consistent=not source_changes and not stale_names,
        source_changes=source_changes,
        stale_rows=len(stale_names),
        stale_files=sorted(stale_names),
        finished=now(),
    )
    write_json(out / "run.json", run, data_root)
    return run


def load_complete(out: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    out = guard_output(out)
    try:
        run = json.loads((out / "run.json").read_text(encoding="utf-8"))
        guard_output(out, Path(run["data_root"]))
        if (
            not run["complete"]
            or run["processed"] != run["expected"]
            or run["schema"] != SCHEMA
            or run["missing"] != 0
            or run["config"] != CONFIG
            or run["identity"]["schema"] != SCHEMA
            or run["identity"]["config"] != CONFIG
        ):
            raise ValueError("incomplete or incompatible audit")
        if (
            digest(out / "inventory.json") != run["inventory_digest"]
            or digest(out / "metadata.json") != run["metadata_digest"]
        ):
            raise ValueError("incomplete or modified audit")
        rows = json.loads((out / "inventory.json").read_text(encoding="utf-8"))
        metadata = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
        if len(rows) != run["expected"] or any(
            not isinstance(r, dict)
            or not r.get("record_complete")
            or not valid_measurement(r)
            or not all(
                isinstance(r.get(k), str)
                for k in (
                    "video_id",
                    "relative_path",
                    "metadata_status",
                    "row_partition",
                    "meaning",
                )
            )
            for r in rows
        ):
            raise ValueError("incomplete audit records")
    except (OSError, KeyError, TypeError) as error:
        raise ValueError("incomplete audit; run inventory first") from error
    return run, rows, metadata


def analyze(out: Path) -> dict[str, Any]:
    run, rows, metadata = load_complete(out)
    stale_names = set(run.get("stale_files", []))
    # Older inventories recorded only a count; no old checksum can be trusted
    # when changed/removed files were detected without their names.
    if "stale_files" not in run and {"files_changed", "files_removed"}.intersection(
        run.get("source_changes", [])
    ):
        stale_names = {row["relative_path"] for row in rows}
    for row in rows:
        if row["relative_path"] in stale_names:
            invalidate_source_row(row)
    manifest = out / "manifest.csv"
    blocked = run.get("consistent") is False
    if blocked:
        guard(manifest, Path(run["data_root"]))
        manifest.unlink(missing_ok=True)
    with csv_sink(
        out / "suspects.csv",
        [
            "left",
            "right",
            "members",
            "distances",
            "duration_delta",
            "reason",
            "status",
            "link_type",
            "protocol_priority",
            "source_evidence",
        ],
    ) as emit:
        summary = summarize(metadata, rows, run, pair_sink=emit)
        for group in summary["byte_duplicate_groups"]:
            emit(
                dict(
                    members=group,
                    link_type="byte",
                    reason="sha256",
                    status="unreviewed_candidate",
                    protocol_priority=any(n in summary["linked_names"] for n in group),
                    source_evidence="identical file SHA256; source identity unconfirmed",
                )
            )
    duplicate_names = {name for group in summary["byte_duplicate_groups"] for name in group}
    linked_names = set(summary["linked_names"])
    visual_names = set(summary["visual_names"])
    for row in rows:
        flags = set(row.get("flags", []))
        for names, flag in [
            (duplicate_names, "byte_duplicate"),
            (linked_names, "test_signer_link"),
            (visual_names, "visual_candidate"),
        ]:
            if row["relative_path"] in names:
                flags.add(flag)
        row["flags"] = sorted(flags)
    summary["audit_identity"] = {
        "analysis_version": ANALYSIS_VERSION,
        **{k: run[k] for k in ("inventory_digest", "metadata_digest", "schema", "config")},
    }
    if blocked:
        summary["manifest_export"] = dict(status="blocked", reason="inconsistent_source")
        summary["source_changes"] = run.get("source_changes", [])
    write_json(out / "summary.json", summary)
    if not blocked:
        write_csv(manifest, rows, MANIFEST)
    return summary


def sample(out: Path, checklist: Path, *, seed: int = 20261204) -> list[str]:
    run, rows, _metadata = load_complete(out)
    checklist = guard(checklist, Path(run["data_root"]), checklist=True)
    if checklist.exists():
        return [
            line.split("|", 2)[1].strip().split(" / ")[0]
            for line in checklist.read_text(encoding="utf-8").splitlines()
            if line.startswith("| ") and " / " in line and not line.startswith("| File")
        ]
    rng = random.Random(seed)
    pool = sorted(rows, key=lambda r: r["relative_path"])
    rng.shuffle(pool)
    selected: list[dict[str, Any]] = []
    reasons: dict[str, list[str]] = {}
    unavailable = []

    def choose(candidates: list[dict[str, Any]], reason: str) -> None:
        if not candidates:
            unavailable.append(reason)
            return
        target = next((row for row in candidates if row not in selected), candidates[0])
        if target not in selected:
            selected.append(target)
        reasons.setdefault(target["relative_path"], []).append(reason)

    durations = sorted(
        (
            r
            for r in pool
            if r["decode_status"] == "expected_stop"
            and number(r.get("duration_estimate")) is not None
        ),
        key=lambda r: (-r["duration_estimate"], r["relative_path"]),
    )
    choose(durations[:1], "longest_by_measured_duration")
    for extension in (".mp4", ".webm"):
        choose([r for r in pool if r["extension"] == extension], extension)
    for split in ("train", "val", "test"):
        choose([r for r in pool if r["row_partition"] == split], split)
    for key in ("meaning", "signer"):
        values = sorted({r[key] for r in pool if r[key]})
        if len(values) < 6:
            unavailable.append(f"{key}_diversity:{len(values)}/6")
        for value in values[:6]:
            choose([r for r in pool if r[key] == value], f"{key}:{value}")
    for suffix in ("B", "N", "T"):
        choose([r for r in pool if r["video_id"].endswith(suffix)], f"variant:{suffix}")
    for name, candidates in [
        ("technical_flags", [r for r in pool if r.get("flags")]),
        (
            "decode_error",
            [r for r in pool if r["decode_status"] not in ("expected_stop", "unverified_stop")],
        ),
        ("unverified_stop", [r for r in pool if r["decode_status"] == "unverified_stop"]),
        ("unlabelled", [r for r in pool if r["metadata_status"] == "missing_row"]),
        (
            "decode_or_orientation",
            [
                r
                for r in pool
                if r["decode_status"] != "expected_stop" or r["orientation"] == "unknown"
            ],
        ),
    ]:
        choose(candidates, name)
    summary_path = out / "summary.json"
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else analyze(out)
    )
    if summary.get("audit_identity") != {
        "analysis_version": ANALYSIS_VERSION,
        **{k: run[k] for k in ("inventory_digest", "metadata_digest", "schema", "config")},
    }:
        summary = analyze(out)
    by_name = {r["relative_path"]: r for r in rows}
    duplicate_group = summary["byte_duplicate_groups"][:1]
    choose([by_name[n] for g in duplicate_group for n in g], "byte_duplicate")
    choose(
        [
            by_name[p[k]]
            for p in summary["representative_visual_pairs"][:1]
            for k in ("left", "right")
        ],
        "visual_candidate",
    )
    pairs = summary["test_signer_links"] or [
        [p["left"], p["right"]] for p in summary["representative_visual_pairs"][:1]
    ]
    if not pairs:
        unavailable.append("protocol_candidate")
    for pair in pairs[:1]:
        for name in pair:
            choose([by_name[name]], "protocol_candidate")
    for row in pool:
        if len(selected) >= 12:
            break
        if row not in selected:
            choose([row], "seeded_fill")
    names = [r["relative_path"] for r in selected]
    coverage = dict(
        clips=len(selected),
        formats=sorted({r["extension"] for r in selected}),
        classes=len({r["meaning"] for r in selected if r["meaning"]}),
        signers=len({r["signer"] for r in selected if r["signer"]}),
        longest_measured=bool(durations),
    )
    # Exclusive creation preserves a filled checklist on all reruns.
    if not checklist.exists():
        checklist.parent.mkdir(parents=True, exist_ok=True)
        guard(checklist, Path(run["data_root"]), checklist=True)
        lines = [
            "# Manual review - NOT VERIFIED",
            f"Seed: {seed}; core_coverage: {json.dumps(coverage, sort_keys=True)}.",
            "An must open >=10 clips, both formats, >=2 classes/signers, one of 10 longest.",
            "Optional groups unavailable: " + ", ".join(unavailable),
            "Protocol gate: " + summary["gate"] + "; review all protocol pairs separately.",
            "| File / ID | Reason | Decode status | Label | Row / signer split "
            "| Open | Orientation | Hands/body | Label match | Notes |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for row in selected:
            cells = [
                row["relative_path"] + " / " + row["video_id"],
                ", ".join(reasons[row["relative_path"]]),
                row["decode_status"],
                row["meaning"],
                row["row_partition"] + " / " + row["signer_partition"],
            ]
            lines.append(
                "| "
                + " | ".join(str(cell).replace("|", "\\|").replace("\n", " ") for cell in cells)
                + " | | | | | |"
            )
        try:
            with checklist.open("x", encoding="utf-8") as stream:
                stream.write("\n\n".join(lines[:5]) + "\n\n" + "\n".join(lines[5:]) + "\n")
        except FileExistsError:
            return sample(out, checklist, seed=seed)
    return names


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("inventory", "analyze", "sample"):
        sub = commands.add_parser(command)
        sub.add_argument("--out", type=Path, required=True)
        if command == "inventory":
            sub.add_argument("--data-root", type=Path, required=True)
        if command == "sample":
            sub.add_argument("--checklist", type=Path, required=True)
            sub.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args(argv)
    try:
        if args.command == "inventory":
            inventory(args.data_root, args.out)
        elif args.command == "analyze":
            analyze(args.out)
        else:
            print(json.dumps(sample(args.out, args.checklist, seed=args.seed)))
    except (ValueError, OSError) as error:
        print(f"audit error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
