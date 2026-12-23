"""bundle.json: mô tả gói suy luận bất biến (thư mục) dùng chung cho train, API và release."""

from typing import Literal, Self

from pydantic import Field, model_validator

from signora.contracts.results import DataTier, ModelRole, VersionInfo
from signora.contracts.sequence import Strict

ModelKind = Literal["svm", "gru", "tcn", "stgcn"]
Vocabulary = Literal["evaluation-subset", "evaluation-447", "app-demo"]
ThresholdSource = Literal["validation", "heuristic"]


class Label(Strict):
    label_id: int = Field(ge=0)
    source_label: str = Field(min_length=1)  # nhãn VieSign gốc, ví dụ bệnh_viện
    label_vi: str = Field(min_length=1)  # dạng hiển thị, ví dụ bệnh viện
    data_tier: DataTier


class Threshold(Strict):
    """Nhận khi score >= accept_score; score_rule nêu cách tính score từ logits."""

    accept_score: float = Field(allow_inf_nan=False)
    score_rule: Literal["max_softmax", "margin"]
    source: ThresholdSource
    note: str


class SegmentationConfig(Strict):
    """Ngưỡng mặc định là heuristic; giá trị chọn trên validation ghi kèm source."""

    start_speed: float = Field(default=0.6, gt=0)  # vai/giây
    stop_speed: float = Field(default=0.3, gt=0)
    min_active_ms: int = Field(default=300, gt=0)
    min_pause_ms: int = Field(default=500, gt=0)
    max_segment_ms: int = Field(default=15_000, gt=0)
    max_gap_ms: int = Field(default=400, gt=0)
    source: ThresholdSource = "heuristic"

    @model_validator(mode="after")
    def _hysteresis(self) -> Self:
        if self.stop_speed > self.start_speed:
            raise ValueError("stop_speed phải <= start_speed")
        return self


class BundleManifest(Strict):
    format_version: Literal["bundle-v1"] = "bundle-v1"
    bundle_version: str = Field(pattern=r"^[A-Za-z0-9._-]{1,80}$")
    model_role: ModelRole
    vocabulary: Vocabulary
    vocabulary_version: str
    model_kind: ModelKind
    model_config_json: dict[str, int | float | str | bool | None]
    feature_schema_version: Literal["kp-v1"] = "kp-v1"
    extractor_version: str
    extractor_asset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    training_manifest_hash: str
    labels: list[Label] = Field(min_length=2)
    threshold: Threshold
    segmentation: SegmentationConfig
    seed: int
    code_sha: str
    files: dict[str, str]  # tên tệp trong gói -> sha256, không gồm bundle.json

    @model_validator(mode="after")
    def _check(self) -> Self:
        if [label.label_id for label in self.labels] != list(range(len(self.labels))):
            raise ValueError("label_id phải liên tục từ 0")
        if (self.vocabulary == "app-demo") != (self.model_role == "app_demo"):
            raise ValueError("vocabulary không khớp model_role")
        if self.model_role == "evaluation" and any(
            label.data_tier != "core_si447" for label in self.labels
        ):
            raise ValueError("bundle evaluation chỉ có nhãn core_si447")
        return self

    def version_info(self) -> VersionInfo:
        return VersionInfo(
            extractor_version=self.extractor_version,
            bundle_version=self.bundle_version,
            model_role=self.model_role,
            vocabulary_version=self.vocabulary_version,
            vocabulary_size=len(self.labels),
            training_manifest_hash=self.training_manifest_hash,
        )
