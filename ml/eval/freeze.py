"""Khoá danh sách run, checkpoint và ngưỡng trước khi mở test.

python -m ml.eval.freeze [--runs-root ...] [--missing-reason "..."] [--synthetic]

Ghi freeze.json một lần duy nhất cho mỗi thư mục kết quả; sau đó run_all từ chối train thêm vào
thư mục đó, còn score_test chỉ chấm đúng những bundle có trong tệp này.
"""

import argparse
import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

from ml.train.clips import DataSource, ManifestSource, SyntheticSource
from ml.train.config import DEFAULT_CONFIG, ExperimentConfig, digest, load_config
from ml.train.gate import GATE_FILE, GateError, require_gate
from ml.train.run_all import CACHE_ROOT, DEFAULT_ROOT, FREEZE_FILE, SYNTHETIC_ROOT, planned
from ml.train.runs import RUN_FILE, read_run, run_fingerprint, write_json
from signora.bundle import load_bundle
from signora.contracts.bundle import Vocabulary

VOCABULARIES: tuple[Vocabulary, ...] = get_args(Vocabulary)


class FreezeError(RuntimeError):
    """Chưa freeze, freeze thiếu run không nêu lý do, hoặc nội dung đã đổi sau freeze."""


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(
    source: DataSource,
    root: Path,
    config: ExperimentConfig,
    missing_reason: str | None = None,
    gate: Path = GATE_FILE,
) -> dict[str, Any]:
    require_gate(source, VOCABULARIES, gate)
    target = root / FREEZE_FILE
    if target.exists():
        raise FreezeError(f"đã freeze: {target}")
    if not (root / "root.json").is_file():
        raise FreezeError(f"chưa có run nào trong {root}")
    marker = json.loads((root / "root.json").read_text(encoding="utf-8"))
    if marker["data_kind"] != source.kind:
        raise FreezeError(f"thư mục chứa kết quả {marker['data_kind']}, không phải {source.kind}")

    runs: list[dict[str, Any]] = []
    missing: list[str] = []
    for vocabulary in VOCABULARIES:
        try:
            specs = planned(root, config, vocabulary)
        except RuntimeError:  # app-demo chưa chọn được kiến trúc
            missing.append(vocabulary)
            continue
        for spec in specs:
            record = read_run(root, spec)
            if record is None:
                missing.append(spec.name)
                continue
            expected = run_fingerprint(spec, config, source.kind, source.hashes(vocabulary))
            if record["fingerprint"] != expected:
                raise FreezeError(f"{spec.name}: cấu hình hoặc manifest khác hiện tại")
            if record["code_sha"].endswith("-dirty") and source.kind != "synthetic":
                raise FreezeError(f"{spec.name}: chạy từ mã chưa commit")
            manifest = load_bundle(
                root / spec.name / "bundle", expected_digest=record["bundle"]["digest"]
            ).manifest
            runs.append(
                {
                    "run": spec.name,
                    "vocabulary": vocabulary,
                    "kind": spec.kind,
                    "seed": spec.seed,
                    "run_sha256": file_sha256(root / spec.name / RUN_FILE),
                    "bundle_version": manifest.bundle_version,
                    "bundle_digest": record["bundle"]["digest"],
                    "threshold": manifest.threshold.model_dump(),
                    "code_sha": record["code_sha"],
                }
            )
    if not runs:
        raise FreezeError("không có run nào để khoá")
    if missing and not missing_reason:
        raise FreezeError(f"còn thiếu run, cần --missing-reason: {missing}")
    body: dict[str, Any] = {
        "format": "signora-freeze-v1",
        "data_kind": source.kind,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "config_version": config.version,
        "config_digest": digest(config.model_dump(mode="json")),
        "manifests": {name: list(source.hashes(name)) for name in VOCABULARIES},
        "runs": runs,
        "missing": missing,
        "missing_reason": missing_reason if missing else None,
    }
    result = {"freeze_id": digest(body), **body}
    write_json(target, result)
    return result


def load_freeze(root: Path, source: DataSource) -> dict[str, Any]:
    """Kiểm mọi thứ đã khoá còn nguyên: nội dung freeze, manifest, run.json và bundle."""
    path = root / FREEZE_FILE
    if not path.is_file():
        raise FreezeError(f"chưa freeze: chạy python -m ml.eval.freeze trước ({path})")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    body = {key: value for key, value in data.items() if key != "freeze_id"}
    if data.get("freeze_id") != digest(body):
        raise FreezeError("freeze.json đã bị sửa")
    if data["data_kind"] != source.kind:
        raise FreezeError(f"freeze thuộc dữ liệu {data['data_kind']}, không phải {source.kind}")
    for name in VOCABULARIES:
        if data["manifests"][name] != list(source.hashes(name)):
            raise FreezeError(f"manifest {name} đã đổi sau freeze")
    for run in data["runs"]:
        if file_sha256(root / run["run"] / RUN_FILE) != run["run_sha256"]:
            raise FreezeError(f"{run['run']}: run.json đã đổi sau freeze")
        load_bundle(root / run["run"] / "bundle", expected_digest=run["bundle_digest"])
    return data


def add_source_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--runs-root", type=Path)
    parser.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    parser.add_argument("--synthetic", action="store_true")


def resolve_source(args: argparse.Namespace) -> tuple[DataSource, Path]:
    source: DataSource = SyntheticSource() if args.synthetic else ManifestSource(args.cache_root)
    return source, args.runs_root or (SYNTHETIC_ROOT if args.synthetic else DEFAULT_ROOT)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_arguments(parser)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--missing-reason")
    args = parser.parse_args(argv)
    source, root = resolve_source(args)
    try:
        result = freeze(source, root, load_config(args.config), args.missing_reason)
    except (GateError, FreezeError) as error:
        parser.exit(2, f"{error}\n")
    print(f"freeze {result['freeze_id'][:12]}: {len(result['runs'])} run")
    print(f"thiếu {len(result['missing'])}: {result['missing']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
