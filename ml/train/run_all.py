"""Chạy tuần tự toàn ma trận validation; dừng lúc nào cũng chạy tiếp được bằng cùng lệnh.

python -m ml.train.run_all --stage validation --vocab evaluation-subset evaluation-447 app-demo

Mỗi vocab evaluation: SVM + 3 mạng x số seed. app-demo: kiến trúc có macro-F1 validation cao nhất
trên evaluation-subset, một seed, có lần fit cuối. Dữ liệu thật cần manifests/GATE_OPEN.json do An
ký; --synthetic chạy thử trên dữ liệu tổng hợp, ghi vào thư mục riêng. Không bao giờ chấm test.
"""

import argparse
import gc
import json
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any, get_args

import numpy as np

from ml.train.clips import DataSource, LearningSets, ManifestSource, SyntheticSource
from ml.train.config import (
    DEFAULT_CONFIG,
    NETWORK_KINDS,
    ExperimentConfig,
    RunSpec,
    load_config,
    matrix,
)
from ml.train.gate import GATE_FILE, GateError, require_gate
from ml.train.runs import code_sha, execute_run, read_run, run_fingerprint, write_json
from ml.train.tracking import Tracker
from signora.contracts.bundle import Vocabulary

DEFAULT_ROOT = Path("D:/signora-derived/runs")
SYNTHETIC_ROOT = Path("D:/signora-derived/runs-synthetic")
CACHE_ROOT = Path("D:/signora-derived/keypoints")
FREEZE_FILE = "freeze.json"
FAILED_FILE = "failed.json"
SELECTION_VOCABULARY: Vocabulary = "evaluation-subset"


def claim_root(root: Path, data_kind: str) -> None:
    """Một thư mục kết quả chỉ chứa một loại dữ liệu và đóng lại sau khi freeze."""
    marker = root / "root.json"
    if (root / FREEZE_FILE).exists():
        raise RuntimeError(f"{root} đã freeze để chấm test, không train thêm vào đây")
    if marker.is_file():
        found = json.loads(marker.read_text(encoding="utf-8"))["data_kind"]
        if found != data_kind:
            raise RuntimeError(f"{root} đang chứa kết quả {found}, không trộn với {data_kind}")
        return
    root.mkdir(parents=True, exist_ok=True)
    write_json(marker, {"data_kind": data_kind})


def select_app_kind(root: Path, config: ExperimentConfig) -> tuple[str, list[dict[str, Any]]]:
    """Trung bình macro-F1 validation theo kiến trúc, chỉ từ evaluation-subset (một chiều)."""
    scores: dict[str, list[float]] = {}
    evidence = []
    for spec in matrix(config, SELECTION_VOCABULARY):
        record = read_run(root, spec)
        if record is None:
            raise RuntimeError(f"app-demo cần {spec.name} chạy xong để chọn kiến trúc")
        value = record["val_metrics"]["macro_f1"]
        scores.setdefault(spec.kind, []).append(value)
        evidence.append({"run": spec.name, "val_macro_f1": value})
    return max(scores, key=lambda kind: float(np.mean(scores[kind]))), evidence


def planned(root: Path, config: ExperimentConfig, vocabulary: Vocabulary) -> list[RunSpec]:
    if vocabulary != "app-demo":
        return matrix(config, vocabulary)
    kind, _ = select_app_kind(root, config)
    return [RunSpec(vocabulary, kind, 0 if kind == "svm" else config.app_seed)]


def _pending(
    root: Path, config: ExperimentConfig, source: DataSource, vocabulary: Vocabulary
) -> list[RunSpec]:
    pending = []
    for spec in planned(root, config, vocabulary):
        record = read_run(root, spec)
        if record is None:
            pending.append(spec)
            continue
        expected = run_fingerprint(spec, config, source.kind, source.hashes(vocabulary))
        if record["fingerprint"] != expected:
            raise RuntimeError(
                f"{spec.name} đã chạy với cấu hình hoặc manifest khác; dùng --runs-root mới"
            )
    return pending


def run_all(
    source: DataSource,
    vocabularies: Sequence[Vocabulary],
    *,
    root: Path,
    config: ExperimentConfig,
    sha: str,
    device: str,
    tracker: Tracker | None,
    gate: Path = GATE_FILE,
) -> dict[str, str]:
    """Trả trạng thái từng run: done | failed. Một run lỗi không chặn các run còn lại."""
    require_gate(source, vocabularies, gate)
    claim_root(root, source.kind)
    status: dict[str, str] = {}
    for vocabulary in vocabularies:
        try:
            specs = planned(root, config, vocabulary)
            pending = _pending(root, config, source, vocabulary)
        except RuntimeError as error:
            if vocabulary != "app-demo":
                raise
            print(f"app-demo: failed: {error}", flush=True)
            status["app-demo"] = "failed"
            continue
        status |= {spec.name: "done" for spec in specs if spec not in pending}
        if not pending:
            continue
        sets: LearningSets = source.learning(
            vocabulary, (config.features("svm"), config.features(NETWORK_KINDS[0]))
        )
        for spec in pending:
            status[spec.name] = _run_one(spec, sets, config, source, root, sha, device, tracker)
        del sets
        gc.collect()
    return status


def _run_one(
    spec: RunSpec,
    sets: LearningSets,
    config: ExperimentConfig,
    source: DataSource,
    root: Path,
    sha: str,
    device: str,
    tracker: Tracker | None,
) -> str:
    failed = root / spec.name / FAILED_FILE
    evidence = select_app_kind(root, config)[1] if spec.vocabulary == "app-demo" else None
    try:
        record = execute_run(
            spec,
            sets,
            config,
            data_kind=source.kind,
            root=root,
            sha=sha,
            device=device,
            tracker=tracker,
            selected_from=evidence,
        )
    except Exception as error:
        write_json(failed, {"run": spec.name, "error": str(error), "trace": traceback.format_exc()})
        print(f"{spec.name}: failed: {error}", flush=True)
        return "failed"
    failed.unlink(missing_ok=True)
    fit = record["fit"]
    print(
        f"{spec.name}: done val_macro_f1={record['val_metrics']['macro_f1']:.4f} "
        f"seconds={fit['seconds']:.0f} epochs={fit.get('epochs', '-')} "
        f"vram_mb={fit['peak_vram_mb'] or '-'}",
        flush=True,
    )
    return "done"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    names = get_args(Vocabulary)
    parser.add_argument("--stage", choices=["validation"], required=True)
    parser.add_argument("--vocab", nargs="+", choices=names, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--runs-root", type=Path)
    parser.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args(argv)

    source: DataSource = SyntheticSource() if args.synthetic else ManifestSource(args.cache_root)
    root = args.runs_root or (SYNTHETIC_ROOT if args.synthetic else DEFAULT_ROOT)
    sha = code_sha()
    if sha.endswith("-dirty") and not args.synthetic:
        parser.error("src/ml/configs còn thay đổi chưa commit; commit trước để truy được mã")
    try:
        require_gate(source, args.vocab)
    except GateError as error:
        parser.exit(2, f"{error}\n")
    status = run_all(
        source,
        args.vocab,
        root=root,
        config=load_config(args.config),
        sha=sha,
        device=args.device,
        tracker=Tracker(),
    )
    done = sum(value == "done" for value in status.values())
    print(f"xong {done}/{len(status)} run trong {root}")
    return 0 if done == len(status) else 1


if __name__ == "__main__":
    raise SystemExit(main())
