"""Đặt alias trong registry MLflow, tải bundle theo alias và xuất gói bàn giao cho B (SN-012).

python -m ml.train.handover --vocab app-demo --alias demo --version 3 --out <thư mục mới>
Bỏ --version khi alias đã đặt từ trước. Thêm --synthetic cho registry dữ liệu tổng hợp.

Kết quả: <out>/bundle/ (đúng những gì API cần) và <out>/handover.json (biên bản). Lệnh chỉ ghi ra
thư mục trên máy, không gửi đi đâu; chuyển cho B là việc của An sau khi duyệt.
"""

import argparse
import re
import shutil
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

from ml.train.config import REPO
from ml.train.runs import write_json
from ml.train.tracking import Downloaded, Tracker, connect, namespace
from signora.bundle import BundleError, load_bundle, read_provenance
from signora.bundle.store import MANIFEST_NAME, PROVENANCE_FILE, weights_file
from signora.contracts.bundle import Vocabulary

RECORD_FILE = "handover.json"
ALIAS = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")  # không toàn số, để không lẫn với phiên bản


class HandoverError(RuntimeError):
    """Gói có thứ không được bàn giao, thiếu nguồn gốc, hoặc đích xuất không hợp lệ."""


def _check(item: Downloaded) -> dict[str, Any]:
    """Chỉ cho qua bundle.json, trọng số suy luận và provenance có lệnh tái lập."""
    manifest = item.recognizer.manifest
    allowed = {weights_file(manifest.model_kind), PROVENANCE_FILE}
    if extra := sorted(set(manifest.files) - allowed):
        raise HandoverError(f"bundle chứa tệp không được bàn giao: {extra}")
    provenance = read_provenance(item.path, item.digest)
    if not (provenance and provenance.get("reproduce_command")):
        raise HandoverError("bundle không có lệnh tái lập, không bàn giao được")
    return provenance


def hand_over(
    tracker: Tracker, name: str, alias: str, out: Path, version: str | None = None
) -> dict[str, Any]:
    """version chỉ được gắn alias sau khi bundle của nó đã tải về và qua mọi phép kiểm."""
    out = out.resolve()
    if not ALIAS.fullmatch(alias):
        raise HandoverError("alias chỉ gồm chữ không dấu, số, gạch; bắt đầu bằng chữ")
    if out.exists():
        raise HandoverError(f"đã tồn tại, không ghi đè: {out}")
    if out.is_relative_to(REPO):
        raise HandoverError("trọng số không được nằm trong repo; chọn thư mục ngoài Git")
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".handover-", dir=out.parent))
    try:
        if version is not None:
            _check(tracker.download(name, version, staging / "check"))
            tracker.set_alias(name, alias, version)
        item = tracker.download(name, alias, staging / "download")
        provenance = _check(item)
        manifest = item.recognizer.manifest
        target = staging / "out" / "bundle"
        target.mkdir(parents=True)
        for file in (MANIFEST_NAME, *manifest.files):
            shutil.copyfile(item.path / file, target / file)
        load_bundle(target, expected_role=manifest.model_role, expected_digest=item.digest)
        record = {
            "format": "signora-handover-v1",
            "registered_model": name,
            "alias": alias,
            "version": item.version,
            "mlflow_run_id": item.run_id,
            "bundle_version": manifest.bundle_version,
            "bundle_digest": item.digest,
            "model_role": manifest.model_role,
            "vocabulary": manifest.vocabulary,
            "extractor_version": manifest.extractor_version,
            "threshold_source": manifest.threshold.source,
            "files": manifest.files,
            "provenance": provenance,
            "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        write_json(staging / "out" / RECORD_FILE, record)
        (staging / "out").rename(out)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return record


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--vocab", choices=get_args(Vocabulary), required=True)
    parser.add_argument("--alias", required=True, help="ví dụ demo")
    parser.add_argument("--version", help="phiên bản trong registry để gắn alias")
    parser.add_argument("--out", type=Path, required=True, help="thư mục mới, ngoài repo")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args(argv)
    if args.version is not None and not args.version.isdigit():
        parser.error("--version là số phiên bản trong registry")
    name = namespace(args.vocab, "synthetic" if args.synthetic else "viesign")
    try:
        tracker = connect()
    except Exception as error:
        parser.exit(2, f"không kết nối được MLflow: {error}\n")
    from mlflow.exceptions import MlflowException

    try:
        record = hand_over(tracker, name, args.alias, args.out, args.version)
    except (HandoverError, BundleError, MlflowException) as error:
        parser.exit(2, f"{error}\n")
    print(f"{name}@{args.alias} -> phiên bản {record['version']} ({record['bundle_version']})")
    print(f"digest {record['bundle_digest']}")
    print(f"đã xuất ra {args.out.resolve()}")
    print("Gửi digest cho B bằng kênh khác với kênh gửi gói; B đối chiếu trước khi nạp.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
