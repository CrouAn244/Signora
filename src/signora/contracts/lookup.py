"""Tra cứu văn bản -> ký hiệu. Offset tính theo ký tự Unicode của văn bản gốc, [start, end)."""

from typing import Literal, Self

from pydantic import Field, model_validator

from signora.contracts.sequence import Strict

MatchType = Literal["exact", "longest", "bm25", "semantic"]
MAX_LOOKUP_TEXT = 500


class LookupRequest(Strict):
    text: str = Field(min_length=1, max_length=MAX_LOOKUP_TEXT)
    top_k: int = Field(default=5, ge=1, le=20)


class IllustrationStep(Strict):
    step_index: int = Field(ge=1)
    step_count: int = Field(ge=1)
    description_vi: str = Field(min_length=1)
    image_url: str


class IllustrationSet(Strict):
    """Bộ ảnh AI đã duyệt trọn bộ, gắn đúng một entry; không dùng cho biến thể khác."""

    illustration_set_version: str
    steps: list[IllustrationStep] = Field(min_length=1)

    @model_validator(mode="after")
    def _complete(self) -> Self:
        count = len(self.steps)
        if [(s.step_index, s.step_count) for s in self.steps] != [
            (i, count) for i in range(1, count + 1)
        ]:
            raise ValueError("bộ minh hoạ thiếu bước hoặc sai thứ tự")
        return self


class Entry(Strict):
    """Một clip/biến thể của một nhãn. region chỉ có khi metadata nguồn có."""

    entry_id: str
    label_vi: str
    region: str | None = None
    video_url: str | None = None
    attribution: str
    rights_status: str
    illustrations: IllustrationSet | None = None


class Match(Strict):
    """bm25/semantic chỉ là ứng viên: needs_confirmation luôn True."""

    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str
    label_vi: str
    match_type: MatchType
    score: float = Field(allow_inf_nan=False)
    needs_confirmation: bool
    variants: list[Entry] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.end <= self.start:
            raise ValueError("offset không hợp lệ")
        if self.match_type in ("bm25", "semantic") and not self.needs_confirmation:
            raise ValueError("ứng viên bm25/semantic phải cần xác nhận")
        return self


class UnsupportedPart(Strict):
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str
    reason: str


class LookupResponse(Strict):
    """matches exact/longest không chồng nhau. Đoạn chỉ có ứng viên bm25/semantic vẫn nằm trong
    unsupported_parts cho tới khi người dùng xác nhận."""

    text: str
    matches: list[Match]
    unsupported_parts: list[UnsupportedPart]
    catalog_version: str
