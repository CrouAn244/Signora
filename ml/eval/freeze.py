"""Khoá danh sách run, checkpoint, ngưỡng và mọi tệp dùng để chấm trước khi mở test.

python -m ml.eval.freeze --recordings <mốc.csv> --videos <thư mục>   (hoặc --no-recordings)
    [--runs-root ...] [--missing-reason "..."]
python -m ml.eval.freeze --synthetic

Ghi freeze.json một lần duy nhất cho mỗi thư mục kết quả. Sau đó run_all từ chối train thêm vào thư
mục đó; score_test và ml.sequences.evaluate --role test chỉ chấm đúng những gì có trong tệp này.
Video tự quay không thêm được sau freeze, nên với dữ liệu thật phải nói rõ có hay không.
"""

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

from ml.data.manifests import load_manifest
from ml.sequences import manifest as sequences
from ml.sequences.annotations import file_sha256, recordings_lock
from ml.sequences.synthetic import synthetic_specs
from ml.train.clips import DataSource, ManifestSource, SyntheticSource
from ml.train.config import DEFAULT_CONFIG, ExperimentConfig, digest, load_config
from ml.train.gate import GATE_FILE, GateError, require_gate
from ml.train.run_all import CACHE_ROOT, DEFAULT_ROOT, FREEZE_FILE, SYNTHETIC_ROOT, planned
from ml.train.runs import RUN_FILE, read_run, run_fingerprint, write_json
from ml.train.segmentation import (
    SegmentationError,
    check_segmentation,
    load_segmentation,
    role_of,
)
from signora.bundle import load_bundle
from signora.contracts.bundle import SegmentationConfig, Vocabulary

FORMAT = "signora-freeze-v2"
VOCABULARIES: tuple[Vocabulary, ...] = get_args(Vocabulary)
NO_RECORDINGS = "Chưa có tệp mốc tự quay lúc freeze; tệp thêm sau freeze không được chấm."


class FreezeError(RuntimeError):
    """Chưa freeze, freeze thiếu run không nêu lý do, hoặc nội dung đã đổi sau freeze."""


def _sequence_hashes(source: DataSource) -> dict[str, str]:
    """Hash từng tệp chuỗi ghép, khoá "<vocab>.<role>"."""
    hashes = {}
    for vocabulary, role in sequences.PUBLISHED:
        name = f"{vocabulary}.{role}"
        if isinstance(source, SyntheticSource):
            hashes[name] = synthetic_specs(source, vocabulary, role)[1]
            continue
        try:
            hashes[name] = file_sha256(sequences.SEQUENCE_DIR / f"{name}.jsonl")
        except OSError as error:
            raise FreezeError(f"không đọc được tệp chuỗi {name}: {error}") from error
    return hashes


def _check_sequences(source: DataSource) -> None:
    """Không khoá tệp chuỗi hỏng hoặc có clip sai role: sau freeze không sửa được nữa."""
    if isinstance(source, SyntheticSource):
        return
    for vocabulary, role in sequences.PUBLISHED:
        path = sequences.SEQUENCE_DIR / f"{vocabulary}.{role}.jsonl"
        try:
            specs, _ = sequences.load_specs(path)
            sequences.check_specs(specs, load_manifest(vocabulary), role)
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise FreezeError(f"{path.name} không hợp lệ: {error}") from error


def _segmentation(source: DataSource) -> dict[str, Any]:
    """Cấu hình phân đoạn của từng vai trò. Hash theo nội dung vì Git có thể đổi xuống dòng."""
    result: dict[str, Any] = {}
    try:
        check_segmentation(source, VOCABULARIES)
        for vocabulary in VOCABULARIES:
            choice = load_segmentation(vocabulary, source.kind)
            result[role_of(vocabulary)] = {
                "locked_choice_sha256": digest(choice.model_dump(mode="json")) if choice else None,
                "chosen_on": choice.examples_source if choice else None,
                "examples_sha256": choice.examples_sha256 if choice else None,
                "config": (choice.config if choice else SegmentationConfig()).model_dump(),
            }
    except SegmentationError as error:
        raise FreezeError(str(error)) from error
    return result


def lock_recordings(marks: Path, videos: Path) -> dict[str, Any]:
    try:
        return {"present": True, **recordings_lock(marks, videos, "test")}
    except (OSError, ValueError) as error:
        raise FreezeError(f"không khoá được video tự quay: {error}") from error


def freeze(
    source: DataSource,
    root: Path,
    config: ExperimentConfig,
    missing_reason: str | None = None,
    gate: Path = GATE_FILE,
    recordings: tuple[Path, Path] | None = None,
) -> dict[str, Any]:
    """recordings: (tệp mốc, thư mục video); None nghĩa là không chấm video tự quay."""
    require_gate(source, VOCABULARIES, gate)
    target = root / FREEZE_FILE
    if target.exists():
        raise FreezeError(f"đã freeze: {target}")
    if not (root / "root.json").is_file():
        raise FreezeError(f"chưa có run nào trong {root}")
    marker = json.loads((root / "root.json").read_text(encoding="utf-8"))
    if marker["data_kind"] != source.kind:
        raise FreezeError(f"thư mục chứa kết quả {marker['data_kind']}, không phải {source.kind}")
    _check_sequences(source)
    segmentation = _segmentation(source)

    runs: list[dict[str, Any]] = []
    expected_runs: list[str] = []
    missing: list[str] = []
    for vocabulary in VOCABULARIES:
        try:
            specs = planned(root, config, vocabulary)
        except RuntimeError:  # app-demo chưa chọn được kiến trúc
            expected_runs.append(vocabulary)
            missing.append(vocabulary)
            continue
        for spec in specs:
            expected_runs.append(spec.name)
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
                root / spec.name / "bundle",
                expected_role=role_of(vocabulary),
                expected_digest=record["bundle"]["digest"],
            ).manifest
            runs.append(
                {
                    "run": spec.name,
                    "vocabulary": vocabulary,
                    "model_role": manifest.model_role,
                    "kind": spec.kind,
                    "seed": spec.seed,
                    "run_sha256": file_sha256(root / spec.name / RUN_FILE),
                    "bundle_version": manifest.bundle_version,
                    "bundle_digest": record["bundle"]["digest"],
                    "threshold": manifest.threshold.model_dump(),
                    "segmentation": manifest.segmentation.model_dump(),
                    "code_sha": record["code_sha"],
                }
            )
    if not runs:
        raise FreezeError("không có run nào để khoá")
    if missing and not missing_reason:
        raise FreezeError(f"còn thiếu run, cần --missing-reason: {missing}")
    body: dict[str, Any] = {
        "format": FORMAT,
        "data_kind": source.kind,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "config_version": config.version,
        "config_digest": digest(config.model_dump(mode="json")),
        "budget": config.budget.model_dump(),
        "seeds": {"networks": list(config.seeds), "svm": [0], "app_demo": [config.app_seed]},
        "manifests": {name: list(source.hashes(name)) for name in VOCABULARIES},
        "sequences": _sequence_hashes(source),
        "tolerance_ms": sequences.TOLERANCE_MS,
        "recordings": lock_recordings(*recordings)
        if recordings
        else {"present": False, "note": NO_RECORDINGS},
        "segmentation": segmentation,
        "planned": expected_runs,
        "runs": runs,
        "missing": missing,
        "missing_reason": missing_reason if missing else None,
    }
    result = {"freeze_id": digest(body), **body}
    write_json(target, result)
    return result


def load_freeze(root: Path, source: DataSource) -> dict[str, Any]:
    """Kiểm mọi thứ đã khoá còn nguyên: nội dung freeze, manifest, chuỗi, phân đoạn, run, bundle.

    Video tự quay kiểm lúc chấm (check_recordings), vì đường dẫn chỉ có ở lệnh chấm.
    """
    path = root / FREEZE_FILE
    if not path.is_file():
        raise FreezeError(f"chưa freeze: chạy python -m ml.eval.freeze trước ({path})")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    body = {key: value for key, value in data.items() if key != "freeze_id"}
    if data.get("freeze_id") != digest(body):
        raise FreezeError("freeze.json đã bị sửa")
    if data["format"] != FORMAT:
        raise FreezeError(f"freeze.json có định dạng {data['format']}, cần {FORMAT}")
    if data["data_kind"] != source.kind:
        raise FreezeError(f"freeze thuộc dữ liệu {data['data_kind']}, không phải {source.kind}")
    for name in VOCABULARIES:
        if data["manifests"][name] != list(source.hashes(name)):
            raise FreezeError(f"manifest {name} đã đổi sau freeze")
    current = _sequence_hashes(source)
    if changed := [name for name in current if data["sequences"].get(name) != current[name]]:
        raise FreezeError(f"tệp chuỗi đã đổi sau freeze: {changed}")
    if data["tolerance_ms"] != sequences.TOLERANCE_MS:
        raise FreezeError("dung sai ranh giới trong mã đã đổi sau freeze")
    for role, value in _segmentation(source).items():
        if data["segmentation"][role] != value:
            raise FreezeError(f"cấu hình phân đoạn {role} đã đổi sau freeze")
    for run in data["runs"]:
        if file_sha256(root / run["run"] / RUN_FILE) != run["run_sha256"]:
            raise FreezeError(f"{run['run']}: run.json đã đổi sau freeze")
        load_bundle(root / run["run"] / "bundle", expected_digest=run["bundle_digest"])
    return data


def check_recordings(frozen: dict[str, Any], marks: Path, videos: Path) -> None:
    """Tệp mốc và video phải đúng là bản đã khoá; gọi trước khi đọc nội dung để chấm."""
    if not frozen["recordings"]["present"]:
        raise FreezeError(f"không chấm video tự quay: {frozen['recordings']['note']}")
    current = lock_recordings(marks, videos)
    if changed := [name for name in current if current[name] != frozen["recordings"][name]]:
        raise FreezeError(f"video tự quay đã đổi sau freeze: {changed}")


def add_source_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--runs-root", type=Path)
    parser.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    parser.add_argument("--synthetic", action="store_true")


def resolve_source(args: argparse.Namespace) -> tuple[DataSource, Path]:
    source: DataSource = SyntheticSource() if args.synthetic else ManifestSource(args.cache_root)
    return source, args.runs_root or (SYNTHETIC_ROOT if args.synthetic else DEFAULT_ROOT)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_source_arguments(parser)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--missing-reason")
    parser.add_argument("--recordings", type=Path, help="CSV mốc nghỉ của video tự quay")
    parser.add_argument("--videos", type=Path, help="thư mục video tự quay")
    parser.add_argument(
        "--no-recordings", action="store_true", help="không chấm video tự quay ở lần chấm này"
    )
    args = parser.parse_args(argv)
    if bool(args.recordings) != bool(args.videos):
        parser.error("--recordings và --videos phải đi cùng nhau")
    if args.synthetic and args.recordings:
        parser.error("--synthetic không đi cùng --recordings")
    if not args.synthetic and bool(args.recordings) == args.no_recordings:
        parser.error("chọn một: --recordings kèm --videos, hoặc --no-recordings (không thêm sau)")
    source, root = resolve_source(args)
    recordings = (args.recordings, args.videos) if args.recordings else None
    try:
        result = freeze(
            source, root, load_config(args.config), args.missing_reason, recordings=recordings
        )
    except (GateError, FreezeError) as error:
        parser.exit(2, f"{error}\n")
    print(f"freeze {result['freeze_id'][:12]}: {len(result['runs'])}/{len(result['planned'])} run")
    print(f"thiếu {len(result['missing'])}: {result['missing']}")
    for role, value in result["segmentation"].items():
        print(f"phân đoạn {role}: nguồn {value['config']['source']}")
    locked = result["recordings"]
    print(f"video tự quay: {locked['clips']} clip" if locked["present"] else locked["note"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
