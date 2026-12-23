"""Cấu hình thực nghiệm (configs/experiment.json): ngân sách chung, lưới SVM, tăng cường."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import Field

from signora.bundle.scoring import ScoreRule
from signora.contracts.bundle import Vocabulary
from signora.contracts.sequence import Strict
from signora.features import NETWORK_FRAMES, SVM_FRAMES, FeatureConfig

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO / "configs" / "experiment.json"
NETWORK_KINDS = ("gru", "tcn", "stgcn")


class SvmConfig(Strict):
    c: tuple[float, ...] = Field(min_length=1)
    gamma_scale: tuple[float, ...] = Field(min_length=1)
    pca_components: int = Field(gt=1)
    score_rule: ScoreRule


class NetworkConfig(Strict):
    width: int = Field(gt=0)
    layers: int = Field(gt=0)
    dropout: float = Field(ge=0, lt=1)


class Budget(Strict):
    """Dùng chung cho cả ba mạng và mọi vocab để so sánh công bằng."""

    max_epochs: int = Field(gt=0)
    patience: int = Field(gt=0)
    batch_size: int = Field(gt=1)
    learning_rate: float = Field(gt=0)
    warmup_epochs: int = Field(ge=0)
    weight_decay: float = Field(ge=0)
    label_smoothing: float = Field(ge=0, lt=1)
    prior_strength: float = Field(ge=0)  # logit adjustment cho mất cân bằng lớp
    max_grad_norm: float = Field(gt=0)


class AugmentConfig(Strict):
    """Chỉ áp cho train. Không có lật ngang: trái/phải mang nghĩa trong ký hiệu."""

    rotate_deg: float = Field(ge=0, le=45)
    scale: float = Field(ge=0, lt=1)
    shift: float = Field(ge=0)
    noise: float = Field(ge=0)
    time_crop: float = Field(ge=0, lt=0.5)
    time_warp: float = Field(ge=0, lt=1)
    hand_drop_probability: float = Field(ge=0, le=1)
    hand_drop_length: float = Field(ge=0, le=1)
    # Tay nghỉ còn thấy ở mỗi đầu: phòng khi bước cắt của signora.features không nhận ra.
    rest_probability: float = Field(ge=0, le=1)
    rest_max_s: float = Field(ge=0)
    # Camera của app có thể chậm hơn video kho.
    low_fps_probability: float = Field(ge=0, le=1)
    min_fps: float = Field(gt=0)


class FeatureOverrides(Strict):
    use_z: bool
    max_gap_ms: int = Field(gt=0)


class ExperimentConfig(Strict):
    version: str
    seeds: tuple[int, ...] = Field(min_length=1)
    app_seed: int
    feature: FeatureOverrides
    svm: SvmConfig
    networks: Mapping[str, NetworkConfig]
    network_score_rule: ScoreRule
    budget: Budget
    augment: AugmentConfig

    def features(self, kind: str) -> FeatureConfig:
        frames = SVM_FRAMES if kind == "svm" else NETWORK_FRAMES
        return FeatureConfig(frames=frames, **self.feature.model_dump())


def load_config(path: Path = DEFAULT_CONFIG) -> ExperimentConfig:
    config = ExperimentConfig.model_validate_json(path.read_bytes())
    if set(config.networks) != set(NETWORK_KINDS):
        raise ValueError(f"networks phải đủ {NETWORK_KINDS}")
    return config


def digest(value: Any) -> str:
    """Hash ổn định của một giá trị JSON."""
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class RunSpec:
    """Một ô của ma trận. SVM tất định nên chỉ có một run, seed ghi 0."""

    vocabulary: Vocabulary
    kind: str
    seed: int

    @property
    def name(self) -> str:
        return f"{self.vocabulary}/{self.kind}-seed{self.seed}"


def matrix(config: ExperimentConfig, vocabulary: Vocabulary) -> list[RunSpec]:
    """SVM trước, rồi từng seed đủ ba mạng: dừng giữa chừng vẫn có bảng cân."""
    return [
        RunSpec(vocabulary, "svm", 0),
        *(RunSpec(vocabulary, kind, seed) for seed in config.seeds for kind in NETWORK_KINDS),
    ]
