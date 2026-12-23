"""Một run: fit, chấm validation, chọn ngưỡng, ghi bundle, ghi run.json, rồi log MLflow.

Có run.json nghĩa là run đã xong; run dở chạy tiếp từ checkpoint. MLflow lỗi không làm hỏng run.
"""

import json
import os
import platform
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ml.eval.metrics import (
    ClassificationReport,
    choose_threshold,
    classification_report,
    rejection_report,
)
from ml.train.clips import ClipSet, LearningSets
from ml.train.config import REPO, ExperimentConfig, RunSpec, digest
from ml.train.memory import PeakRam
from ml.train.segmentation import load_segmentation
from ml.train.svm import SvmGrid, fit_svm, with_invalid
from ml.train.tracking import RunLogger, push_run
from signora.bundle import bundle_digest, load_bundle, write_bundle
from signora.bundle.scoring import ScoreRule, class_scores
from signora.contracts.bundle import SegmentationConfig
from signora.features import FEATURE_VERSION
from signora.keypoints import ASSET_SHA256, EXTRACTOR_VERSION

RUN_FILE = "run.json"
HISTORY_FILE = "history.json"
PROVENANCE_FORMAT = "signora-provenance-v1"
# Không có mốc thời gian: cùng run, cùng lệnh chạy lại phải ra cùng digest bundle.
PROVENANCE_KEYS = (
    "run",
    "seed",
    "data_kind",
    "code_sha",
    "config_version",
    "config_digest",
    "fingerprint",
    "feature_version",
    "manifest_sha256",
    "unknown_sha256",
    "reproduce_command",
)
MIN_INDEPENDENT_DEV = 20  # ít hơn thì ngưỡng app sau refit chỉ là kế thừa, ghi heuristic

Logits = Callable[[ClipSet], NDArray[Any]]


@dataclass(slots=True)
class Fitted:
    weights: bytes
    logits: Logits
    model_config: dict[str, Any]
    info: dict[str, Any]
    history: list[dict[str, float]]
    trials: list[dict[str, float]]
    stop_epoch: int | None = None
    svm_choice: tuple[float, float] | None = None


def code_sha() -> str:
    """SHA của mã đang chạy; có hậu tố -dirty khi src, ml hoặc configs còn thay đổi chưa commit."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    dirty = git("status", "--porcelain", "--", "src", "ml", "configs")
    return git("rev-parse", "HEAD") + ("-dirty" if dirty else "")


def run_fingerprint(
    spec: RunSpec, config: ExperimentConfig, data_kind: str, hashes: tuple[str, str]
) -> str:
    """Mọi thứ quyết định kết quả trừ phiên bản mã (mã ghi riêng ở code_sha)."""
    if spec.kind == "svm":
        method: dict[str, Any] = config.svm.model_dump()
    else:
        method = {
            "network": config.networks[spec.kind].model_dump(),
            "budget": config.budget.model_dump(),
            "augment": config.augment.model_dump(),
            "score_rule": config.network_score_rule,
        }
    # Nằm trong bundle nên thuộc về run; mỗi nhánh đọc tệp của riêng mình.
    locked = load_segmentation(spec.vocabulary, data_kind)
    method["segmentation"] = (locked or SegmentationConfig()).model_dump(mode="json")
    return digest(
        {
            "run": spec.name,
            "data_kind": data_kind,
            "manifests": list(hashes),
            "extractor": [EXTRACTOR_VERSION, ASSET_SHA256],
            "features": config.features(spec.kind).to_json(),
            "method": method,
        }
    )


def _fit_svm(
    train: ClipSet,
    val: ClipSet,
    config: ExperimentConfig,
    num_labels: int,
    seed: int,
    choice: tuple[float, float] | None = None,
) -> Fitted:
    grid = SvmGrid(config.svm.c, config.svm.gamma_scale, config.svm.pca_components)
    if choice is not None:
        grid = replace(grid, c=(choice[0],), gamma_scale=(choice[1],))
    fit = fit_svm(
        train.svm_matrix(),
        train.valid_labels,
        val.svm_matrix(),
        val.labels,
        val.valid,
        num_labels,
        grid,
        seed,
    )
    chosen = fit.chosen
    return Fitted(
        weights=fit.model.to_bytes(),
        logits=lambda clips: fit.model.logits(clips.svm_matrix()),
        model_config={f"svm.{k}": v for k, v in chosen.items()},
        info={"seconds": fit.seconds, "peak_vram_mb": None, "device": "cpu", **chosen},
        history=[],
        trials=fit.trials,
        svm_choice=(chosen["C"], chosen["gamma_scale"]),
    )


def _fit_network(
    kind: str,
    train: ClipSet,
    val: ClipSet | None,
    config: ExperimentConfig,
    num_labels: int,
    seed: int,
    device: str,
    checkpoint: Path,
    fingerprint: str,
    code_sha: str,
    stop_epoch: int | None = None,
) -> Fitted:
    from ml.train.network import fit_network, logits_from_weights

    features, network_config = config.features(kind), config.networks[kind]
    fit = fit_network(
        kind,
        train,
        val,
        num_labels,
        features=features,
        network_config=network_config,
        budget=config.budget,
        augmentation=config.augment,
        seed=seed,
        device=device,
        checkpoint=checkpoint,
        fingerprint=fingerprint,
        code_sha=code_sha,
        stop_epoch=stop_epoch,
    )
    return Fitted(
        weights=fit.weights,
        logits=lambda clips: logits_from_weights(
            fit.weights, kind, clips, num_labels, features, network_config
        ),
        model_config={f"model.{k}": v for k, v in network_config.model_dump().items()},
        info={
            "seconds": fit.seconds,
            "peak_vram_mb": fit.peak_vram_mb,
            "device": device,
            "epochs": fit.epochs,
            "best_epoch": fit.best_epoch,
            "parameters": fit.parameters,
            "code_shas": fit.code_shas,
        },
        history=fit.history,
        trials=[],
        stop_epoch=fit.best_epoch,
    )


def score_clips(
    clips: ClipSet, logits: NDArray[Any], rule: ScoreRule
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Dự đoán và điểm top-1 trên toàn tập; clip hỏng có dự đoán INVALID và điểm -inf."""
    scores = np.full(len(clips.valid), -np.inf)
    if len(logits):
        scores[clips.valid] = class_scores(logits, rule).max(axis=1)
    return with_invalid(logits.argmax(axis=1).astype(np.int64), clips.valid), scores


@dataclass(frozen=True, slots=True)
class Chosen:
    report: ClassificationReport
    rejection: dict[str, Any]


def _choose(
    fitted: Fitted, known: ClipSet, unknown: ClipSet, rule: ScoreRule, classes: int
) -> Chosen:
    """Chấm validation và chọn ngưỡng từ chối; không nhận clip test."""
    predicted, scores = score_clips(known, fitted.logits(known), rule)
    _, negative = score_clips(unknown, fitted.logits(unknown), rule)
    correct = predicted == known.labels
    accept = choose_threshold(scores, correct, negative)
    return Chosen(
        classification_report(known.labels, predicted, classes),
        asdict(rejection_report(scores, correct, negative, accept)),
    )


def _describe(clips: ClipSet, signers: int | None) -> dict[str, Any]:
    return {
        "clips": len(clips.valid),
        "valid": int(clips.valid.sum()),
        "invalid_reasons": clips.invalid_reasons,
        "signers": signers,
    }


def _check_bundle(path: Path, clips: ClipSet, logits: NDArray[Any]) -> None:
    """Bundle nạp lại từ đĩa phải cho cùng điểm với lúc chọn ngưỡng."""
    recognizer = load_bundle(path)
    for i in range(min(16, len(logits))):
        again = recognizer.logits(clips.prepared(i))
        if not np.allclose(again, logits[i], rtol=1e-4, atol=1e-3):
            raise RuntimeError("bundle nạp lại cho điểm khác với lúc huấn luyện")


def execute_run(
    spec: RunSpec,
    sets: LearningSets,
    config: ExperimentConfig,
    *,
    data_kind: str,
    root: Path,
    sha: str,
    device: str,
    tracker: RunLogger | None,
    selected_from: list[dict[str, Any]] | None = None,
    command: str | None = None,
) -> dict[str, Any]:
    """command: lệnh tái lập, ghi vào run.json, provenance của bundle và MLflow."""
    if sets.vocabulary != spec.vocabulary:
        raise ValueError("dữ liệu không thuộc vocab của run")
    app = spec.vocabulary == "app-demo"
    out = root / spec.name
    out.mkdir(parents=True, exist_ok=True)
    fingerprint = run_fingerprint(
        spec, config, data_kind, (sets.manifest_sha256, sets.unknown_sha256)
    )
    segmentation = load_segmentation(spec.vocabulary, data_kind)
    started = datetime.now(UTC)
    classes = len(sets.labels)
    train, val, unknown = (part.of(spec.kind) for part in (sets.train, sets.val, sets.unknown_val))

    def fit(learn: ClipSet, check: ClipSet | None, stage: str, prior: Fitted | None) -> Fitted:
        with PeakRam() as ram:
            result = fit_stage(learn, check, stage, prior)
        # Gồm cả dữ liệu đã nạp; run chạy tiếp từ checkpoint chỉ tính lần chạy cuối.
        result.info["peak_ram_mb"] = ram.mb
        return result

    def fit_stage(
        learn: ClipSet, check: ClipSet | None, stage: str, prior: Fitted | None
    ) -> Fitted:
        if spec.kind == "svm":
            assert check is not None
            choice = prior.svm_choice if prior else None
            return _fit_svm(learn, check, config, classes, spec.seed, choice)
        return _fit_network(
            spec.kind,
            learn,
            check if prior is None else None,
            config,
            classes,
            spec.seed,
            device,
            out / f"{stage}.pt",
            f"{fingerprint}-{stage}",
            sha,
            prior.stop_epoch if prior else None,
        )

    fitted = fit(train, val, "checkpoint", None)
    rule: ScoreRule = config.svm.score_rule if spec.kind == "svm" else config.network_score_rule
    chosen = _choose(fitted, val, unknown, rule, classes)
    source, note = "validation", "Chọn trên val in-vocab và unknown-val"
    record: dict[str, Any] = {
        "run": spec.name,
        "vocabulary": spec.vocabulary,
        "kind": spec.kind,
        "seed": spec.seed,
        "data_kind": data_kind,
        "fingerprint": fingerprint,
        "config_version": config.version,
        "config_digest": digest(config.model_dump(mode="json")),
        "reproduce_command": command,
        "feature_version": FEATURE_VERSION,
        "manifest_sha256": sets.manifest_sha256,
        "unknown_sha256": sets.unknown_sha256,
        "code_sha": sha,
        "environment": _environment(),
        "train": _describe(train, sets.signers.get("train")),
        "val": _describe(val, sets.signers.get("val")),
        "unknown_val": _describe(unknown, sets.signers.get("unknown_val")),
        "labels_without_train": sorted(set(range(classes)) - set(train.valid_labels.tolist())),
        "fit": fitted.info,
        "val_metrics": chosen.report.summary(),
        "trials": fitted.trials,
        "segmentation": segmentation.model_dump(mode="json") if segmentation else None,
    }
    if app:
        # Lần fit cuối thêm app-dev thuộc SI447-train; tham số đã khoá từ lượt trên. Ngưỡng chọn
        # lại trên phần app-dev mà lần fit cuối không học và không chung người.
        assert sets.refit is not None and sets.refit_val is not None
        refit, rest = sets.refit.of(spec.kind), sets.refit_val.of(spec.kind)
        fitted = fit(refit, rest, "refit", fitted)
        record["refit"] = _describe(refit, sets.signers.get("refit")) | {"fit": fitted.info}
        record["refit_val"] = _describe(rest, sets.signers.get("refit_val"))
        record["selected_from"] = selected_from
        note = "Chọn trên app-dev độc lập signer với lần fit cuối và unknown-val của app"
        if rest.valid.sum() >= MIN_INDEPENDENT_DEV:
            chosen = _choose(fitted, rest, unknown, rule, classes)
        else:
            source = "heuristic"
            note = "Kế thừa ngưỡng trước lần fit cuối vì app-dev độc lập quá ít; chưa hiệu chuẩn"
        note += ". Từ bổ sung không có clip dev"
    record["rejection"] = chosen.rejection
    record["threshold"] = {
        "accept_score": chosen.rejection["threshold"],
        "score_rule": rule,
        "source": source,
        "note": note,
    }

    bundle_dir = out / "bundle"
    if bundle_dir.exists():  # run trước dở dang sau bước ghi bundle, chưa có run.json
        shutil.rmtree(bundle_dir)
    manifest = write_bundle(
        bundle_dir,
        {
            "bundle_version": f"{spec.name.replace('/', '-')}-{fingerprint[:8]}-{sha[:7]}",
            "model_role": "app_demo" if app else "evaluation",
            "vocabulary": spec.vocabulary,
            "vocabulary_version": sets.vocabulary_version,
            "model_kind": spec.kind,
            "model_config_json": {**config.features(spec.kind).to_json(), **fitted.model_config},
            "extractor_version": sets.extractor_version,
            "extractor_asset_sha256": sets.extractor_asset_sha256,
            "training_manifest_hash": sets.manifest_sha256,
            "labels": sets.labels,
            "threshold": record["threshold"],
            "segmentation": segmentation.config if segmentation else SegmentationConfig(),
            "seed": spec.seed,
            "code_sha": sha,
        },
        fitted.weights,
        provenance={"format": PROVENANCE_FORMAT, **{key: record[key] for key in PROVENANCE_KEYS}},
    )
    _check_bundle(bundle_dir, val, fitted.logits(val))
    record["bundle"] = {"version": manifest.bundle_version, "digest": bundle_digest(bundle_dir)}
    record["started_at"] = started.isoformat(timespec="seconds")
    record["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    write_json(out / HISTORY_FILE, fitted.history)
    write_json(out / RUN_FILE, record)
    if tracker is not None:
        push_run(tracker, out)
    return record


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_run(root: Path, spec: RunSpec) -> dict[str, Any] | None:
    path = root / spec.name / RUN_FILE
    if not path.is_file():
        return None
    record: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return record


def _environment() -> dict[str, str]:
    result = {"python": platform.python_version(), "machine": platform.processor()}
    for name in ("numpy", "scikit-learn", "torch"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = "absent"
    if result["torch"] != "absent":
        import torch

        if torch.cuda.is_available():
            result["gpu"] = torch.cuda.get_device_name(0)
    return result
