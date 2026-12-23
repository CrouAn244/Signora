"""Thông điệp WebSocket /v1/stream. Mỗi thông điệp là một JSON có trường type.

Thứ tự: hello -> hello_ack | incompatible (đóng), start -> frames* -> end | cancel | reset.
end: server chốt nốt đoạn dở rồi gửi closed. cancel: bỏ đoạn dở, gửi closed. Sau closed có thể
start phiên mới (session_id mới) trên cùng kết nối. reset: bỏ đoạn dở, giữ phiên, seq/t_ms và
segment_id vẫn tăng tiếp. Kết nối lại luôn mở phiên mới. Client khử trùng theo
(session_id, segment_id).
"""

from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from signora.contracts.results import ApiError, SegmentResult, VersionInfo
from signora.contracts.sequence import MAX_CHUNK_FRAMES, Frame, Id, Strict


class Hello(Strict):
    type: Literal["hello"] = "hello"
    client_version: str
    schema_version: str
    extractor_version: str
    expected_bundle_version: str | None = None


class Start(Strict):
    type: Literal["start"] = "start"
    session_id: Id
    fps_nominal: float = Field(gt=0, le=240, allow_inf_nan=False)
    width: int = Field(gt=0, le=16_384)
    height: int = Field(gt=0, le=16_384)


class Frames(Strict):
    type: Literal["frames"] = "frames"
    session_id: Id
    frames: list[Frame] = Field(min_length=1, max_length=MAX_CHUNK_FRAMES)


class End(Strict):
    type: Literal["end"] = "end"
    session_id: Id


class Cancel(Strict):
    type: Literal["cancel"] = "cancel"
    session_id: Id


class Reset(Strict):
    type: Literal["reset"] = "reset"
    session_id: Id


class HelloAck(Strict):
    type: Literal["hello_ack"] = "hello_ack"
    version: VersionInfo


class Incompatible(Strict):
    type: Literal["incompatible"] = "incompatible"
    version: VersionInfo
    reasons: list[str] = Field(min_length=1)


class SegmentEvent(Strict):
    type: Literal["segment"] = "segment"
    result: SegmentResult


class ErrorEvent(Strict):
    type: Literal["error"] = "error"
    session_id: Id | None = None
    fatal: bool = False
    error: ApiError


class Closed(Strict):
    type: Literal["closed"] = "closed"
    session_id: Id
    reason: Literal["end", "cancel", "error"]
    segments: int = Field(ge=0)
    frames: int = Field(ge=0)
    missing_frames: int = Field(ge=0)


ClientMessage = Annotated[
    Hello | Start | Frames | End | Cancel | Reset, Field(discriminator="type")
]
ServerMessage = Annotated[
    HelloAck | Incompatible | SegmentEvent | ErrorEvent | Closed, Field(discriminator="type")
]
CLIENT_MESSAGE: TypeAdapter[ClientMessage] = TypeAdapter(ClientMessage)
SERVER_MESSAGE: TypeAdapter[ServerMessage] = TypeAdapter(ServerMessage)
