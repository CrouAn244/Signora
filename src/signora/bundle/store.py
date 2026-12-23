"""Đọc/ghi thư mục bundle. Mọi tệp được kiểm sha256 trên chính byte sẽ phân tích."""

import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from signora.bundle.scoring import class_scores
from signora.bundle.svm import SvmModel
from signora.contracts.bundle import BundleManifest
from signora.contracts.interfaces import Prediction
from signora.contracts.results import Candidate, ModelRole, SegmentStatus
from signora.contracts.sequence import KeypointArrays
from signora.features import (
    FeatureConfig,
    InvalidSequence,
    Prepared,
    channel_count,
    network_channels,
    prepare,
    svm_features,
)

MANIFEST_NAME = "bundle.json"
SVM_FILE = "svm.npz"
NETWORK_FILE = "weights.pt"
# Tuỳ chọn: lệnh tái lập và hash của lần train. Nằm trong danh sách files của bundle.json nên được
# digest phủ, và bundle không có tệp này vẫn nạp như trước.
PROVENANCE_FILE = "provenance.json"
MAX_TOP_K = 10
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class BundleError(ValueError):
    """Bundle hỏng, thiếu/thừa tệp, sai hash, sai vai trò hoặc không tương thích."""


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def weights_file(model_kind: str) -> str:
    return SVM_FILE if model_kind == "svm" else NETWORK_FILE


def bundle_digest(path: Path | str) -> str:
    """Digest của cả gói: sha256 của bundle.json, tệp này đã chứa sha256 mọi tệp còn lại."""
    return sha256_hex((Path(path) / MANIFEST_NAME).read_bytes())


def write_bundle(
    out: Path | str,
    manifest: Mapping[str, Any],
    weights: bytes,
    provenance: Mapping[str, Any] | None = None,
) -> BundleManifest:
    """Ghi bundle mới (không ghi đè); manifest là các trường BundleManifest trừ files."""
    target = Path(out)
    if target.exists():
        raise BundleError(f"đã tồn tại, bundle là bất biến: {target}")
    name = weights_file(str(manifest["model_kind"]))
    contents = {name: weights}
    if provenance is not None:
        text = json.dumps(provenance, ensure_ascii=False, indent=2) + "\n"
        contents[PROVENANCE_FILE] = text.encode("utf-8")
    files = {key: sha256_hex(data) for key, data in contents.items()}
    checked = BundleManifest.model_validate({**manifest, "files": files})
    _build_logits(checked, weights)  # từ chối ghi gói không nạp lại được
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".bundle-", dir=target.parent))
    try:
        for key, data in contents.items():
            (staging / key).write_bytes(data)
        text = checked.model_dump_json(indent=2) + "\n"
        (staging / MANIFEST_NAME).write_bytes(text.encode("utf-8"))
        os.replace(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return checked


def _read_verified(
    path: Path, expected_role: ModelRole | None, expected_digest: str | None
) -> tuple[BundleManifest, dict[str, bytes]]:
    try:
        raw = (path / MANIFEST_NAME).read_bytes()
    except OSError as error:
        raise BundleError(f"không đọc được {MANIFEST_NAME} trong {path}") from error
    if expected_digest is not None and sha256_hex(raw) != expected_digest:
        raise BundleError("digest của bundle không khớp giá trị tin cậy")
    try:
        manifest = BundleManifest.model_validate_json(raw)
    except ValidationError as error:
        raise BundleError(f"{MANIFEST_NAME} không hợp lệ: {error}") from error
    if expected_role is not None and manifest.model_role != expected_role:
        raise BundleError(f"cần vai trò {expected_role}, bundle là {manifest.model_role}")
    if any(not _SAFE_NAME.fullmatch(name) for name in manifest.files):
        raise BundleError("tên tệp trong bundle không hợp lệ")
    required = weights_file(manifest.model_kind)
    if required not in manifest.files:
        raise BundleError(f"bundle {manifest.model_kind} thiếu {required} trong danh sách tệp")
    present = {item.name for item in path.iterdir()} - {MANIFEST_NAME}
    if missing := sorted(set(manifest.files) - present):
        raise BundleError(f"bundle thiếu tệp: {missing}")
    if extra := sorted(present - set(manifest.files)):
        raise BundleError(f"bundle thừa tệp: {extra}")
    contents: dict[str, bytes] = {}
    for name, digest in manifest.files.items():
        try:
            data = (path / name).read_bytes()
        except OSError as error:
            raise BundleError(f"không đọc được {name}") from error
        if sha256_hex(data) != digest:
            raise BundleError(f"sai sha256: {name}")
        contents[name] = data
    return manifest, contents


def read_provenance(path: Path | str, expected_digest: str | None = None) -> dict[str, Any] | None:
    """Nội dung provenance.json sau khi kiểm toàn gói; None với bundle cũ không có tệp này."""
    _, contents = _read_verified(Path(path), None, expected_digest)
    if PROVENANCE_FILE not in contents:
        return None
    try:
        value = json.loads(contents[PROVENANCE_FILE])
    except ValueError as error:
        raise BundleError(f"{PROVENANCE_FILE} không phải JSON") from error
    if not isinstance(value, dict):
        raise BundleError(f"{PROVENANCE_FILE} không phải một đối tượng JSON")
    return value


LogitsFn = Callable[[Prepared], NDArray[Any]]


def _build_logits(manifest: BundleManifest, weights: bytes) -> tuple[FeatureConfig, LogitsFn]:
    try:
        feature_config = FeatureConfig.from_json(manifest.model_config_json)
        if manifest.model_kind == "svm":
            return feature_config, _svm_logits(manifest, feature_config, weights)
        return feature_config, _network_logits(manifest, feature_config, weights)
    except ImportError as error:
        raise BundleError(f"thiếu thư viện để chạy {manifest.model_kind}: {error}") from error
    except BundleError:
        raise
    except Exception as error:
        raise BundleError(f"không nạp được mô hình {manifest.model_kind}: {error}") from error


def _svm_logits(manifest: BundleManifest, config: FeatureConfig, weights: bytes) -> LogitsFn:
    model = SvmModel.from_bytes(weights)
    if model.classes != len(manifest.labels):
        raise BundleError(f"mô hình có {model.classes} lớp, nhãn có {len(manifest.labels)}")
    blank = np.zeros((config.frames, 67, 3), np.float32)
    dim = svm_features(Prepared(blank, np.zeros((config.frames, 67), np.bool_), 0.1)).shape[0]
    if model.input_dim != dim:
        raise BundleError(f"SVM cần {model.input_dim} đặc trưng, pipeline sinh {dim}")
    return lambda prepared: model.logits(svm_features(prepared)[None])[0]


def _network_logits(manifest: BundleManifest, config: FeatureConfig, weights: bytes) -> LogitsFn:
    import torch

    from signora.bundle.networks import build_network

    model_config = {
        key.removeprefix("model."): value
        for key, value in manifest.model_config_json.items()
        if key.startswith("model.")
    }
    network = build_network(
        manifest.model_kind, channel_count(config), len(manifest.labels), model_config
    )
    state = torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True)
    network.load_state_dict(state, strict=True)
    if any(not torch.isfinite(p).all() for p in network.state_dict().values()):
        raise BundleError("trọng số có NaN hoặc Inf")
    network.eval().requires_grad_(False)

    def logits(prepared: Prepared) -> NDArray[Any]:
        x = network_channels(prepared.points, prepared.mask, prepared.dt_s, config)
        with torch.inference_mode():
            result: NDArray[Any] = network(torch.from_numpy(x[None])).numpy()[0]
        return result

    return logits


class BundleRecognizer:
    """Chỉ đọc sau khi tạo nên dùng được từ nhiều luồng."""

    def __init__(self, manifest: BundleManifest, features: FeatureConfig, logits: LogitsFn) -> None:
        self._manifest = manifest
        self._features = features
        self._logits = logits

    @property
    def manifest(self) -> BundleManifest:
        return self._manifest

    def logits(self, prepared: Prepared) -> NDArray[Any]:
        """[C] logits của một chuỗi đã chuẩn hoá bằng đúng cấu hình đặc trưng của bundle."""
        return self._logits(prepared)

    def predict(self, sequence: KeypointArrays, top_k: int = 3) -> Prediction:
        if top_k < 1:
            raise ValueError("top_k phải >= 1")
        started = time.perf_counter()
        try:
            prepared = prepare(sequence, self._features)
        except InvalidSequence as error:
            elapsed = (time.perf_counter() - started) * 1000
            return Prediction(SegmentStatus.INVALID_INPUT, (), str(error), elapsed)
        normalized = time.perf_counter()
        threshold = self._manifest.threshold
        logits = self._logits(prepared)
        if not np.isfinite(logits).all():
            raise RuntimeError("mô hình trả giá trị không hữu hạn")
        scores = class_scores(logits, threshold.score_rule)
        order = np.argsort(-scores, kind="stable")[: min(top_k, MAX_TOP_K, len(scores))]
        candidates = tuple(
            Candidate(
                label_id=int(i),
                label_vi=self._manifest.labels[i].label_vi,
                score=float(scores[i]),
                data_tier=self._manifest.labels[i].data_tier,
            )
            for i in order
        )
        accepted = candidates[0].score >= threshold.accept_score
        return Prediction(
            SegmentStatus.ACCEPTED if accepted else SegmentStatus.UNCERTAIN,
            candidates,
            None if accepted else "Điểm nhận diện dưới ngưỡng chấp nhận",
            (normalized - started) * 1000,
            (time.perf_counter() - normalized) * 1000,
        )


def load_bundle(
    path: Path | str,
    *,
    expected_role: ModelRole | None = None,
    expected_digest: str | None = None,
) -> BundleRecognizer:
    """Raise BundleError nếu gói không nguyên vẹn. expected_digest lấy từ release manifest."""
    manifest, contents = _read_verified(Path(path), expected_role, expected_digest)
    features, logits = _build_logits(manifest, contents[weights_file(manifest.model_kind)])
    return BundleRecognizer(manifest, features, logits)
