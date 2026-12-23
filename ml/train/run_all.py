"""Chạy tuần tự toàn ma trận validation; dừng lúc nào cũng chạy tiếp được bằng cùng lệnh.

python -m ml.train.run_all --stage validation --vocab evaluation-subset evaluation-447 app-demo

Mỗi vocab evaluation: SVM + 3 mạng x số seed. app-demo: kiến trúc có macro-F1 validation cao nhất
trên evaluation-subset, một seed, có lần fit cuối. Dữ liệu thật cần manifests/GATE_OPEN.json do An
ký; --synthetic chạy thử trên dữ liệu tổng hợp, ghi vào thư mục riêng. Không bao giờ chấm test.
Cache và MLflow được kiểm trước khi train. MLflow lỗi giữa chừng thì đẩy bù bằng ml.train.tracking.
"""

import argparse
import ctypes
import gc
import json
import subprocess
import sys
import traceback
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

import numpy as np

from ml.train.clips import DataSource, LearningSets, ManifestSource, SyntheticSource
from ml.train.config import (
    DEFAULT_CONFIG,
    NETWORK_KINDS,
    REPO,
    ExperimentConfig,
    RunSpec,
    load_config,
    matrix,
)
from ml.train.gate import GATE_FILE, GateError, require_gate
from ml.train.runs import code_sha, execute_run, read_run, run_fingerprint, write_json
from ml.train.segmentation import SegmentationError, check_segmentation
from ml.train.tracking import RunLogger, connect, pending_runs
from signora.contracts.bundle import Vocabulary

DEFAULT_ROOT = Path("D:/signora-derived/runs")
SYNTHETIC_ROOT = Path("D:/signora-derived/runs-synthetic")
CACHE_ROOT = Path("D:/signora-derived/keypoints")
REPRODUCE_ROOT = "D:/signora-derived/runs-reproduce"  # tách khỏi kết quả đã freeze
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


def reproduce_command(vocabulary: Vocabulary, data_kind: str, options: Sequence[str] = ()) -> str:
    """Lệnh chạy lại cả vocab ở code_sha của run. app-demo cần evaluation-subset để chọn kiến trúc.

    Thư mục kết quả luôn là thư mục riêng, vì thư mục gốc có thể đã freeze.
    """
    vocabularies = [vocabulary] if vocabulary != "app-demo" else [SELECTION_VOCABULARY, vocabulary]
    root = REPRODUCE_ROOT + ("" if data_kind == "viesign" else f"-{data_kind}")
    command = ["python", "-m", "ml.train.run_all", "--stage", "validation", "--vocab"]
    command += [*vocabularies, "--runs-root", root, "--no-mlflow", *options]
    return subprocess.list2cmdline(command)


def _options(args: argparse.Namespace) -> list[str]:
    """Tuỳ chọn khác mặc định có ảnh hưởng tới kết quả, để ghi vào lệnh tái lập."""
    options = ["--device", args.device]
    if args.synthetic:
        options.append("--synthetic")
    elif args.cache_root != CACHE_ROOT:
        options += ["--cache-root", args.cache_root.as_posix()]
    config = args.config.resolve()
    if config != DEFAULT_CONFIG:
        inside = config.is_relative_to(REPO)
        options += ["--config", (config.relative_to(REPO) if inside else config).as_posix()]
    return options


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
                + (", hoặc --redo-app-demo để chỉ chạy lại app" * (vocabulary == "app-demo"))
            )
    return pending


def _supersede_app(root: Path, config: ExperimentConfig, source: DataSource) -> None:
    """Dời run app-demo khác cấu hình hiện tại sang superseded/ để chạy lại; không xoá gì.

    evaluation không đọc gì từ app-demo nên giữ nguyên.
    """
    try:
        specs = planned(root, config, "app-demo")
    except RuntimeError:  # chưa chọn được kiến trúc thì cũng chưa có gì để dời
        return
    for spec in specs:
        folder, record = root / spec.name, read_run(root, spec)
        if record is None:  # dở dang: không rõ checkpoint thuộc cấu hình nào
            stale = any(folder.glob("*.pt"))
        else:
            expected = run_fingerprint(spec, config, source.kind, source.hashes("app-demo"))
            stale = record["fingerprint"] != expected
        if stale:
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
            target = root / "app-demo" / "superseded" / f"{folder.name}-{stamp}"
            target.parent.mkdir(exist_ok=True)
            folder.rename(target)
            print(f"{spec.name}: bản cũ dời sang {target}", flush=True)


def _fail(path: Path, name: str, error: Exception, attempts: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    trace = "".join(traceback.format_exception(error))
    write_json(path, {"run": name, "error": str(error), "attempts": attempts, "trace": trace})
    print(f"{name}: failed: {error}", flush=True)


def _check_sources(
    source: DataSource, vocabularies: Sequence[Vocabulary], root: Path, config: ExperimentConfig
) -> set[Vocabulary]:
    """Kiểm cấu hình và cache của mọi vocab trước khi train; trả các vocab không chạy được."""
    broken: set[Vocabulary] = set()
    for vocabulary in vocabularies:
        try:
            if not _pending(root, config, source, vocabulary):
                continue
        except RuntimeError:
            if vocabulary != "app-demo":  # app-demo còn chờ evaluation-subset chạy xong
                raise
        failed = root / vocabulary / FAILED_FILE
        try:
            source.check(vocabulary)
        except Exception as error:
            _fail(failed, vocabulary, error)
            broken.add(vocabulary)
        else:
            failed.unlink(missing_ok=True)
    return broken


def run_all(
    source: DataSource,
    vocabularies: Sequence[Vocabulary],
    *,
    root: Path,
    config: ExperimentConfig,
    sha: str,
    device: str,
    tracker: RunLogger | None,
    gate: Path = GATE_FILE,
    redo_app: bool = False,
    options: Sequence[str] = (),
) -> dict[str, str]:
    """Trả trạng thái từng run: done | failed; vocab không chạy được thì chỉ có tên vocab.

    Một run hoặc một vocab lỗi không chặn phần còn lại. options: tuỳ chọn ghi vào lệnh tái lập.
    """
    require_gate(source, vocabularies, gate)
    check_segmentation(source, vocabularies)
    claim_root(root, source.kind)
    broken = _check_sources(source, vocabularies, root, config)
    if redo_app and "app-demo" in vocabularies and "app-demo" not in broken:
        _supersede_app(root, config, source)
    status: dict[str, str] = {}
    for vocabulary in vocabularies:
        if vocabulary in broken:
            status[vocabulary] = "failed"
            continue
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
        try:
            sets: LearningSets = source.learning(
                vocabulary, (config.features("svm"), config.features(NETWORK_KINDS[0]))
            )
        except Exception as error:
            _fail(root / vocabulary / FAILED_FILE, vocabulary, error)
            status[vocabulary] = "failed"
            continue
        command = reproduce_command(vocabulary, source.kind, options)
        for spec in pending:
            status[spec.name] = _run_one(
                spec, sets, config, source, root, sha, device, tracker, command
            )
        del sets
        gc.collect()
    return status


def _maybe_transient(error: Exception) -> bool:
    """Hết bộ nhớ, lỗi driver GPU, tệp đang bị giữ: có thể qua được khi chạy lại từ checkpoint."""
    if isinstance(error, MemoryError | PermissionError | TimeoutError | ConnectionError):
        return True
    text = str(error).lower()
    signs = ("out of memory", "not enough memory", "cuda error", "cudnn error")
    return isinstance(error, RuntimeError) and any(sign in text for sign in signs)


def _release_memory() -> None:
    gc.collect()
    if "torch" in sys.modules:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_one(
    spec: RunSpec,
    sets: LearningSets,
    config: ExperimentConfig,
    source: DataSource,
    root: Path,
    sha: str,
    device: str,
    tracker: RunLogger | None,
    command: str,
) -> str:
    failed = root / spec.name / FAILED_FILE
    evidence = select_app_kind(root, config)[1] if spec.vocabulary == "app-demo" else None
    for attempt in (1, 2):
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
                command=command,
            )
            break
        except Exception as error:
            _fail(failed, spec.name, error, attempt)
            if attempt == 2 or not _maybe_transient(error):
                return "failed"
        print(f"{spec.name}: thử lại một lần từ checkpoint", flush=True)
        _release_memory()  # ngoài except: traceback còn giữ tensor của lần trước
    failed.unlink(missing_ok=True)
    fit = record["fit"]
    print(
        f"{spec.name}: done val_macro_f1={record['val_metrics']['macro_f1']:.4f} "
        f"seconds={fit['seconds']:.0f} epochs={fit.get('epochs', '-')} "
        f"vram_mb={fit['peak_vram_mb'] or '-'}",
        flush=True,
    )
    return "done"


class _PowerStatus(ctypes.Structure):
    _fields_ = (
        ("ac_line", ctypes.c_ubyte),
        ("battery_flag", ctypes.c_ubyte),
        ("battery_percent", ctypes.c_ubyte),
        ("saver", ctypes.c_ubyte),
        ("life_s", ctypes.c_ulong),
        ("full_life_s", ctypes.c_ulong),
    )


def on_battery() -> bool | None:
    """True khi máy đang chạy pin; None khi hệ điều hành không cho biết."""
    if sys.platform != "win32":
        return None
    status = _PowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return None
    return {0: True, 1: False}.get(status.ac_line)


def warn_power() -> None:
    if on_battery():
        print(
            "cảnh báo: máy đang chạy pin. Cắm sạc trước khi train: chạy pin GPU bị giảm xung và "
            "máy có thể ngủ hoặc tắt giữa chừng (chạy lại cùng lệnh sẽ tiếp tục từ checkpoint)",
            flush=True,
        )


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
    parser.add_argument("--no-mlflow", action="store_true", help="không ghi MLflow, đẩy bù sau")
    parser.add_argument(
        "--redo-app-demo",
        action="store_true",
        help="app-demo đã chạy với cấu hình khác (ví dụ vừa khoá phân đoạn): dời bản cũ, chạy lại",
    )
    args = parser.parse_args(argv)

    source: DataSource = SyntheticSource() if args.synthetic else ManifestSource(args.cache_root)
    root = args.runs_root or (SYNTHETIC_ROOT if args.synthetic else DEFAULT_ROOT)
    sha = code_sha()
    if sha.endswith("-dirty") and not args.synthetic:
        parser.error("src/ml/configs còn thay đổi chưa commit; commit trước để truy được mã")
    try:
        require_gate(source, args.vocab)
        check_segmentation(source, args.vocab)
    except (GateError, SegmentationError) as error:
        parser.exit(2, f"{error}\n")
    warn_power()
    tracker: RunLogger | None = None
    if not args.no_mlflow:
        try:
            tracker = connect()
        except Exception as error:
            parser.exit(
                2,
                f"không kết nối được MLflow: {error}\nBật lại MLflow, hoặc thêm --no-mlflow để "
                "train trước rồi đẩy bù bằng python -m ml.train.tracking\n",
            )
    status = run_all(
        source,
        args.vocab,
        root=root,
        config=load_config(args.config),
        sha=sha,
        device=args.device,
        tracker=tracker,
        redo_app=args.redo_app_demo,
        options=_options(args),
    )
    done = sum(value == "done" for value in status.values())
    print(f"xong {done}/{len(status)} run trong {root}")
    if waiting := len(pending_runs(root)):
        print(f"{waiting} run chưa có trên MLflow: python -m ml.train.tracking --runs-root {root}")
    return 0 if done == len(status) else 1


if __name__ == "__main__":
    raise SystemExit(main())
