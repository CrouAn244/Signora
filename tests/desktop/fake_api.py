"""API giả đúng hợp đồng cho test và chụp màn hình: FastAPI + uvicorn trên cổng loopback bất kỳ."""

import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field

import uvicorn
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect

from signora.contracts.lookup import LookupRequest, LookupResponse
from signora.contracts.results import (
    ApiError,
    Candidate,
    ErrorCode,
    ModelRole,
    SegmentResult,
    SegmentStatus,
    VersionInfo,
    incompatibilities,
)
from signora.contracts.sequence import KeypointSequence
from signora.contracts.stream import (
    CLIENT_MESSAGE,
    Cancel,
    Closed,
    End,
    ErrorEvent,
    Frames,
    Hello,
    HelloAck,
    Incompatible,
    Reset,
    SegmentEvent,
    Start,
)

EXTRACTOR = "fake-extractor-1"


def version_info(**changes: object) -> VersionInfo:
    values: dict[str, object] = {
        "extractor_version": EXTRACTOR,
        "bundle_version": "demo-1",
        "model_role": "app_demo",
        "vocabulary_version": "app-v1",
        "vocabulary_size": 104,
        "training_manifest_hash": "0" * 64,
    }
    return VersionInfo.model_validate(values | changes)


def candidates(*words: str, top: float = 0.91) -> list[Candidate]:
    """Từ có dấu * ở cuối thuộc nhóm ít dữ liệu."""
    return [
        Candidate(
            label_id=sum(map(ord, word.rstrip("*"))),
            label_vi=word.rstrip("*"),
            score=round(top / (index * 4 + 1), 3),
            data_tier="supplemental_low_data" if word.endswith("*") else "core_si447",
        )
        for index, word in enumerate(words)
    ]


def segment(
    words: list[str],
    *,
    status: SegmentStatus = SegmentStatus.ACCEPTED,
    session_id: str = "s1",
    segment_id: int = 0,
    t_start_ms: int = 0,
    t_end_ms: int = 900,
    bundle_version: str = "demo-1",
    model_role: ModelRole = "app_demo",
) -> SegmentResult:
    accepted = status is SegmentStatus.ACCEPTED
    invalid = status is SegmentStatus.INVALID_INPUT
    top_k = [] if invalid else candidates(*words, top=0.91 if accepted else 0.38)
    best = top_k[0] if accepted else None
    return SegmentResult(
        session_id=session_id,
        segment_id=segment_id,
        t_start_ms=t_start_ms,
        t_end_ms=t_end_ms,
        status=status,
        label_id=best.label_id if best else None,
        label_vi=best.label_vi if best else None,
        score=best.score if best else None,
        data_tier=best.data_tier if best else None,
        top_k=top_k,
        reason="không thấy tay trong đoạn" if invalid else None,
        bundle_version=bundle_version,
        model_role=model_role,
    )


@dataclass
class Script:
    """Hành vi của API; test đổi trực tiếp các trường này."""

    version: VersionInfo = field(default_factory=version_info)
    recognize: Callable[[KeypointSequence], SegmentResult] = lambda _: segment(["cảm ơn", "chào"])
    lookup: Callable[[LookupRequest], LookupResponse] | None = None
    media: dict[str, tuple[str, bytes]] = field(default_factory=dict)
    has_model: bool = True
    version_delay_s: float = 0.0
    error: tuple[int, ApiError] | None = None  # áp cho mọi route REST trừ version
    delay_s: float = 0.0
    # Luồng: cứ frames_per_segment frame thì chốt từ kế tiếp trong stream_words.
    stream_words: list[tuple[list[str], SegmentStatus]] = field(default_factory=list)
    frames_per_segment: int = 5
    duplicate_events: bool = False
    drop_after_segments: int | None = None
    ignore_end: bool = False
    fatal: ErrorCode | None = None
    session_error: ErrorCode | None = None  # lỗi rồi closed(error), kết nối vẫn mở
    # Ghi lại những gì client đã gửi.
    sequences: list[KeypointSequence] = field(default_factory=list)
    messages: list[object] = field(default_factory=list)


class _Failure(Exception):
    def __init__(self, status: int, error: ApiError) -> None:
        self.status = status
        self.error = error


def create_fake_app(script: Script) -> FastAPI:
    app = FastAPI()

    @app.exception_handler(_Failure)
    def _on_failure(_: Request, failure: _Failure) -> Response:
        return Response(failure.error.model_dump_json(), failure.status)

    def gate() -> None:
        time.sleep(script.delay_s)
        if script.error:
            raise _Failure(*script.error)

    @app.get("/v1/version")
    def version() -> VersionInfo:
        time.sleep(script.version_delay_s)
        if not script.has_model:
            raise _Failure(503, ApiError(code=ErrorCode.NOT_READY, message="chưa có bundle"))
        return script.version

    @app.post("/v1/recognize")
    def recognize(sequence: KeypointSequence) -> SegmentResult:
        script.sequences.append(sequence)
        gate()
        return script.recognize(sequence)

    @app.post("/v1/lookup")
    def lookup(request: LookupRequest) -> LookupResponse:
        gate()
        assert script.lookup is not None
        return script.lookup(request)

    @app.get("/v1/media/{name:path}")
    def media(name: str) -> Response:
        gate()
        if name not in script.media:
            raise _Failure(404, ApiError(code=ErrorCode.NOT_FOUND, message="không có clip"))
        kind, content = script.media[name]
        return Response(content, media_type=kind)

    @app.websocket("/v1/stream")
    async def stream(socket: WebSocket) -> None:
        await socket.accept()
        with suppress(WebSocketDisconnect):
            await _serve(socket, script)

    return app


async def _serve(socket: WebSocket, script: Script) -> None:
    hello = CLIENT_MESSAGE.validate_json(await socket.receive_text())
    assert isinstance(hello, Hello)
    script.messages.append(hello)
    reasons = incompatibilities(
        script.version,
        client_version=hello.client_version,
        schema_version=hello.schema_version,
        extractor_version=hello.extractor_version,
    )
    if reasons:
        await socket.send_text(
            Incompatible(version=script.version, reasons=reasons).model_dump_json()
        )
        await socket.close(1008)
        return
    await socket.send_text(HelloAck(version=script.version).model_dump_json())
    session, frames, segments, first_t = "", 0, 0, 0
    words = iter(script.stream_words)
    while True:
        message = CLIENT_MESSAGE.validate_json(await socket.receive_text())
        script.messages.append(message)
        match message:
            case Start(session_id=session):
                frames, segments = 0, 0
            case Reset():
                pass
            case Frames(frames=chunk):
                if script.fatal:
                    error = ApiError(code=script.fatal, message="lỗi giả")
                    await socket.send_text(ErrorEvent(fatal=True, error=error).model_dump_json())
                    # Như API thật: thiếu khung đóng thì uvicorn cắt TCP khi client còn đang gửi,
                    # và lý do lỗi có thể mất trước khi client kịp đọc.
                    await socket.close(1008)
                    return
                if script.session_error:
                    error = ApiError(code=script.session_error, message="lỗi giả")
                    closed = Closed(
                        session_id=session, reason="error", segments=0, frames=0, missing_frames=0
                    )
                    for reply in (ErrorEvent(session_id=session, error=error), closed):
                        await socket.send_text(reply.model_dump_json())
                    continue
                for frame in chunk:
                    if frames % script.frames_per_segment == 0:
                        first_t = frame.t_ms
                    frames += 1
                    if frames % script.frames_per_segment:
                        continue
                    item = next(words, None)
                    if item is None:
                        continue
                    result = segment(
                        item[0],
                        status=item[1],
                        session_id=session,
                        segment_id=segments,
                        t_start_ms=first_t,
                        t_end_ms=frame.t_ms,
                        bundle_version=script.version.bundle_version,
                        model_role=script.version.model_role,
                    )
                    segments += 1
                    event = SegmentEvent(result=result).model_dump_json()
                    for _ in range(2 if script.duplicate_events else 1):
                        await socket.send_text(event)
                    if segments == script.drop_after_segments:
                        await socket.close(1011)
                        return
            case End() | Cancel():
                if script.ignore_end:
                    continue
                await socket.send_text(
                    Closed(
                        session_id=session,
                        reason="end" if isinstance(message, End) else "cancel",
                        segments=segments,
                        frames=frames,
                        missing_frames=0,
                    ).model_dump_json()
                )


class FakeApi:
    """with FakeApi() as api: api.url, api.script."""

    def __init__(self, port: int = 0) -> None:
        self.script = Script()
        config = uvicorn.Config(
            create_fake_app(self.script), host="127.0.0.1", port=port, log_level="critical"
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def __enter__(self) -> "FakeApi":
        self._thread.start()
        deadline = time.monotonic() + 10
        while not self._server.started:
            if time.monotonic() > deadline:
                raise RuntimeError("API giả không khởi động được")
            time.sleep(0.01)
        return self

    def __exit__(self, *_: object) -> None:
        self._server.should_exit = True
        self._server.force_exit = True
        self._thread.join(10)

    @property
    def url(self) -> str:
        port = self._server.servers[0].sockets[0].getsockname()[1]
        return f"http://127.0.0.1:{port}"
