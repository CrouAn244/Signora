"""Chuỗi keypoint: dạng mảng trong tiến trình và dạng gửi qua REST/WebSocket."""

from dataclasses import dataclass
from typing import Annotated, Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from signora.contracts.codec import (
    NUM_POINTS,
    BoolArray,
    FloatArray,
    IntArray,
    decode_mask,
    decode_points,
    encode_mask,
    encode_points,
)

MAX_REST_FRAMES = 900
MAX_REST_BODY_BYTES = 2_000_000
MAX_CHUNK_FRAMES = 60
MAX_WS_MESSAGE_BYTES = 128_000
MAX_SESSION_FRAMES = 54_000  # 30 phút ở 30 fps

Id = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9._-]+$")]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


@dataclass(frozen=True, slots=True)
class KeypointArrays:
    """Chuỗi T frame. x, y theo tỷ lệ ảnh [0, 1]; z theo thang của x (MediaPipe).

    Điểm có mask False không có toạ độ: giá trị là 0 chỉ để lấp chỗ, không được dùng để tính.
    Khi tính khoảng cách phải nhân x với width và y với height (ảnh không vuông).
    """

    points: FloatArray  # [T, 67, 3]
    mask: BoolArray  # [T, 67]
    t_ms: IntArray  # [T], tăng nghiêm ngặt
    width: int
    height: int

    def __post_init__(self) -> None:
        frames = self.t_ms.shape[0] if self.t_ms.ndim == 1 else -1
        if self.points.shape != (frames, NUM_POINTS, 3) or self.mask.shape != (frames, NUM_POINTS):
            raise ValueError("points/mask/t_ms không khớp shape")
        if self.mask.dtype != np.bool_:
            raise ValueError("mask phải là bool")
        if not np.isfinite(self.points).all():
            raise ValueError("points có NaN hoặc Inf")
        if frames > 1 and not (np.diff(self.t_ms) > 0).all():
            raise ValueError("t_ms phải tăng nghiêm ngặt")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("kích thước ảnh phải dương")

    def __len__(self) -> int:
        return int(self.t_ms.shape[0])

    def slice(self, start: int, stop: int) -> "KeypointArrays":
        return KeypointArrays(
            self.points[start:stop],
            self.mask[start:stop],
            self.t_ms[start:stop],
            self.width,
            self.height,
        )


class Frame(Strict):
    seq: int = Field(ge=0)
    t_ms: int = Field(ge=0)
    points_b64: str
    mask_b64: str

    @model_validator(mode="after")
    def _check_payload(self) -> Self:
        decode_points(self.points_b64)
        decode_mask(self.mask_b64)
        return self


def check_order(frames: list[Frame], after_seq: int = -1, after_t_ms: int = -1) -> None:
    """seq và t_ms tăng nghiêm ngặt; seq nhảy cóc nghĩa là có frame bị mất (gap)."""
    for frame in frames:
        if frame.seq <= after_seq:
            raise ValueError("seq phải tăng nghiêm ngặt")
        if frame.t_ms <= after_t_ms:
            raise ValueError("t_ms phải tăng nghiêm ngặt")
        after_seq, after_t_ms = frame.seq, frame.t_ms


class KeypointSequence(Strict):
    schema_version: Literal["kp-v1"] = "kp-v1"
    extractor_version: str = Field(min_length=1, max_length=128)
    fps_nominal: float = Field(gt=0, le=240, allow_inf_nan=False)
    width: int = Field(gt=0, le=16_384)
    height: int = Field(gt=0, le=16_384)
    frames: list[Frame] = Field(min_length=1, max_length=MAX_REST_FRAMES)

    @model_validator(mode="after")
    def _check_frames(self) -> Self:
        check_order(self.frames)
        return self


def encode_frames(arrays: KeypointArrays, first_seq: int = 0) -> list[Frame]:
    return [
        Frame(
            seq=first_seq + i,
            t_ms=int(arrays.t_ms[i]),
            points_b64=encode_points(arrays.points[i]),
            mask_b64=encode_mask(arrays.mask[i]),
        )
        for i in range(len(arrays))
    ]


def decode_frames(frames: list[Frame], width: int, height: int) -> KeypointArrays:
    return KeypointArrays(
        np.stack([decode_points(f.points_b64) for f in frames]),
        np.stack([decode_mask(f.mask_b64) for f in frames]),
        np.array([f.t_ms for f in frames], dtype=np.int64),
        width,
        height,
    )
