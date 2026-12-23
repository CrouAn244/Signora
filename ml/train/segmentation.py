"""Cấu hình phân đoạn đã khoá: ml.sequences.tune ghi, run_all đọc, cùng một định dạng.

configs/segmentation-evaluation.json  cho evaluation-subset và evaluation-447
configs/segmentation-app-demo.json    cho app-demo

Hai nhánh không dùng chung tệp và tệp ghi rõ được chọn trên dữ liệu nào, nên ngưỡng app không thể
lọt sang evaluation. Thiếu tệp thì dùng mặc định heuristic của hợp đồng.
"""

from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import Field, ValidationError, model_validator

from ml.train.clips import DataSource
from ml.train.config import REPO
from signora.contracts.bundle import SegmentationConfig, Vocabulary
from signora.contracts.results import ModelRole
from signora.contracts.sequence import Strict

SEGMENTATION_DIR = REPO / "configs"
ExamplesSource = Literal["composed", "self_recorded"]


class SegmentationError(RuntimeError):
    """Tệp khoá phân đoạn hỏng, sai vai trò, hoặc không thuộc dữ liệu đang dùng."""


def role_of(vocabulary: Vocabulary) -> ModelRole:
    return "app_demo" if vocabulary == "app-demo" else "evaluation"


class SegmentationChoice(Strict):
    format: Literal["signora-segmentation-v1"] = "signora-segmentation-v1"
    model_role: ModelRole
    vocabulary: Vocabulary
    data_kind: Literal["viesign", "synthetic"]
    examples_source: ExamplesSource
    role: Literal["val"]
    manifest_sha256: str  # manifest của vocabulary lúc chọn
    examples_sha256: str  # tệp chuỗi ghép hoặc CSV mốc nghỉ
    examples: int = Field(gt=0)
    code_sha: str
    config: SegmentationConfig
    scores: dict[str, Any]

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.model_role != role_of(self.vocabulary):
            raise ValueError("model_role không khớp vocabulary")
        if self.model_role == "evaluation" and self.examples_source != "composed":
            raise ValueError("evaluation chỉ chọn trên SI447, không trên video tự quay")
        if self.config.source != "validation":
            raise ValueError("config.source phải là validation")
        return self


def segmentation_file(vocabulary: Vocabulary, data_kind: str) -> Path:
    name = "app-demo" if role_of(vocabulary) == "app_demo" else "evaluation"
    suffix = "" if data_kind == "viesign" else f".{data_kind}"
    return SEGMENTATION_DIR / f"segmentation-{name}{suffix}.json"


def read_choice(path: Path, vocabulary: Vocabulary, data_kind: str) -> SegmentationChoice:
    try:
        choice = SegmentationChoice.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as error:
        raise SegmentationError(f"{path.name} không hợp lệ: {error}") from error
    if choice.model_role != role_of(vocabulary):
        raise SegmentationError(
            f"{path.name} chọn cho {choice.model_role}, không dùng cho {role_of(vocabulary)}"
        )
    if choice.data_kind != data_kind:
        raise SegmentationError(f"{path.name} chọn trên {choice.data_kind}, không phải {data_kind}")
    return choice


def load_segmentation(vocabulary: Vocabulary, data_kind: str) -> SegmentationChoice | None:
    path = segmentation_file(vocabulary, data_kind)
    return read_choice(path, vocabulary, data_kind) if path.is_file() else None


def check_segmentation(source: DataSource, vocabularies: Iterable[Vocabulary]) -> None:
    """Tệp đã khoá phải được chọn trên đúng manifest hiện tại; gọi trước khi train."""
    for vocabulary in vocabularies:
        choice = load_segmentation(vocabulary, source.kind)
        if choice and choice.manifest_sha256 != source.hashes(choice.vocabulary)[0]:
            raise SegmentationError(
                f"{segmentation_file(vocabulary, source.kind).name} chọn trên manifest "
                f"{choice.vocabulary} khác bản hiện tại; chạy lại ml.sequences.tune"
            )
