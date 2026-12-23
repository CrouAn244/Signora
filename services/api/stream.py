"""WS /v1/stream: máy trạng thái giao thức theo docstring của signora.contracts.stream.

Mỗi kết nối có một vòng đọc và mỗi phiên có một worker xử lý tuần tự các frame trong backlog.
Quy tắc phía server bổ sung cho hợp đồng:
- Mỗi start hợp lệ nhận đúng một closed; sau closed không còn segment nào của phiên đó.
- end và reset chạy theo thứ tự sau các frame đã gửi trước nó; cancel có tác dụng ngay.
- Lỗi trong phiên (dữ liệu sai, overflow, hết giờ) gửi error + closed(error) và giữ kết nối;
  frame đến muộn của phiên đã đóng bị bỏ qua. Lỗi fatal thì đóng kết nối.
- Backlog đầy: ngừng đọc socket (TCP tự làm client chậm lại), quá ws_backlog_wait_s mà vẫn
  chưa có chỗ mới báo buffer_overflow.
"""

import asyncio
import contextlib
import itertools
import time
from collections import deque
from dataclasses import dataclass, field

from pydantic import ValidationError
from starlette.websockets import WebSocket, WebSocketDisconnect

from services.api.engine import Engine
from services.api.errors import ApiFailure, validation_failure
from services.api.logs import log
from services.api.metrics import Metrics
from services.api.settings import Settings
from signora.contracts.interfaces import Segment, Segmenter
from signora.contracts.results import ApiError, ErrorCode, incompatibilities
from signora.contracts.sequence import (
    MAX_SESSION_FRAMES,
    MAX_WS_MESSAGE_BYTES,
    Frame,
    check_order,
    decode_frames,
)
from signora.contracts.stream import (
    CLIENT_MESSAGE,
    Cancel,
    ClientMessage,
    Closed,
    End,
    ErrorEvent,
    Frames,
    Hello,
    HelloAck,
    Incompatible,
    Reset,
    SegmentEvent,
    ServerMessage,
    Start,
)

MAX_SOFT_ERRORS = 20
_connection_ids = itertools.count(1)


@dataclass(slots=True)
class _Work:
    kind: type[Frames] | type[End] | type[Reset]
    received_at: float
    frames: list[Frame] = field(default_factory=list)


class StreamLimits:
    """Bộ đếm chung mọi kết nối của một app."""

    def __init__(self) -> None:
        self.connections = 0
        self.sessions = 0


class _Backlog:
    """Hàng đợi giới hạn theo số frame, tính cả frame đang xử lý dở."""

    def __init__(self, limit: int, metrics: Metrics) -> None:
        self._limit = limit
        self._metrics = metrics
        self._items: deque[_Work] = deque()
        self._changed = asyncio.Event()
        self._frames = 0
        self._closed = False

    async def put(self, work: _Work, wait_s: float) -> bool:
        """False: hết wait_s vẫn không đủ chỗ. Phiên đã đóng thì bỏ work và trả True."""
        weight = len(work.frames)
        try:
            async with asyncio.timeout(wait_s):
                while not self._closed and self._frames + weight > self._limit:
                    self._changed.clear()
                    await self._changed.wait()
        except TimeoutError:
            return False
        if not self._closed:
            self._items.append(work)
            self._add(weight)
        return True

    async def get(self) -> _Work:
        while not self._items:
            self._changed.clear()
            await self._changed.wait()
        return self._items.popleft()

    def done(self, work: _Work) -> None:
        if not self._closed:
            self._add(-len(work.frames))

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._items.clear()
            self._add(-self._frames)

    def _add(self, frames: int) -> None:
        self._frames += frames
        self._metrics.ws_backlog.inc(frames)
        self._changed.set()


@dataclass(slots=True)
class _Session:
    session_id: str
    width: int
    height: int
    segmenter: Segmenter
    backlog: _Backlog
    opened_at: float
    worker: asyncio.Task[None] | None = None
    ending: bool = False
    closed: bool = False
    last_seq: int = -1
    last_t_ms: int = -1
    frames: int = 0
    missing: int = 0
    segments: int = 0


class _Fatal(Exception):
    """Gửi error fatal rồi đóng kết nối."""

    def __init__(self, error: ApiError, close_code: int = 1008) -> None:
        super().__init__(error.code.value)
        self.error = error
        self.close_code = close_code


def _error(code: ErrorCode, message: str) -> ApiError:
    return ApiError(code=code, message=message)


class StreamConnection:
    def __init__(
        self,
        ws: WebSocket,
        engine: Engine | None,
        settings: Settings,
        metrics: Metrics,
        limits: StreamLimits,
    ) -> None:
        self._ws = ws
        self._engine = engine  # giữ nguyên suốt kết nối: phiên không thể đổi bundle giữa chừng
        self._settings = settings
        self._metrics = metrics
        self._limits = limits
        self._session: _Session | None = None
        self._recent: deque[str] = deque(maxlen=64)  # session_id đã đóng trên kết nối này
        self._send_lock = asyncio.Lock()
        self._soft_errors = 0
        self._main: asyncio.Task[object] | None = None
        self._lost = False
        self._id = next(_connection_ids)

    async def run(self) -> None:
        self._main = asyncio.current_task()
        await self._ws.accept()
        self._limits.connections += 1
        self._metrics.ws_connections.inc()
        try:
            await self._serve()
        except _Fatal as fatal:
            await self._close_fatal(fatal)
        except WebSocketDisconnect:
            pass
        except Exception:
            log("ws_error", level=40, exc_info=True, connection=self._id)
            await self._close_fatal(_Fatal(_error(ErrorCode.INTERNAL, "Lỗi nội bộ"), 1011))
        except asyncio.CancelledError:
            if not self._lost:
                raise
            if self._main is not None:
                self._main.uncancel()
        finally:
            self._limits.connections -= 1
            self._metrics.ws_connections.dec()
            if self._session is not None:
                await self._close_session(self._session, "disconnect")

    # --- vòng đọc ---

    async def _serve(self) -> None:
        engine = self._engine
        if engine is None or engine.segmenter_factory is None:
            raise _Fatal(_error(ErrorCode.NOT_READY, "API chưa sẵn sàng nhận diện chuỗi"), 1013)
        if self._limits.connections > self._settings.ws_max_connections:
            raise _Fatal(_error(ErrorCode.SESSION_LIMIT, "Quá số kết nối cho phép"), 1013)
        if not await self._handshake(engine):
            return
        while True:
            message = await self._next_message()
            if message is None:
                continue
            if isinstance(message, Hello):
                await self._fail(_error(ErrorCode.PROTOCOL, "hello chỉ gửi một lần"))
            elif isinstance(message, Start):
                await self._start(engine, message)
            else:
                await self._in_session(message)

    async def _handshake(self, engine: Engine) -> bool:
        try:
            async with asyncio.timeout(self._settings.ws_hello_timeout_s):
                text = await self._receive()
        except TimeoutError:
            raise _Fatal(_error(ErrorCode.TIMEOUT, "Không nhận được hello")) from None
        try:
            hello = CLIENT_MESSAGE.validate_json(text)
        except ValidationError as error:
            raise _Fatal(validation_failure(error).error) from None
        if not isinstance(hello, Hello):
            raise _Fatal(_error(ErrorCode.PROTOCOL, "Thông điệp đầu tiên phải là hello"))
        reasons = incompatibilities(
            engine.version,
            client_version=hello.client_version,
            schema_version=hello.schema_version,
            extractor_version=hello.extractor_version,
        )
        if hello.expected_bundle_version not in (None, engine.version.bundle_version):
            reasons.append(f"bundle đang chạy là {engine.version.bundle_version}")
        if reasons:
            self._metrics.errors.labels("ws", ErrorCode.INCOMPATIBLE.value).inc()
            await self._send(Incompatible(version=engine.version, reasons=reasons))
            await self._ws.close(1008)
            return False
        await self._send(HelloAck(version=engine.version))
        return True

    async def _receive(self) -> str:
        message = await self._ws.receive()
        if message["type"] == "websocket.disconnect":
            raise WebSocketDisconnect(message.get("code", 1005))
        text = message.get("text")
        if text is None:
            raise _Fatal(_error(ErrorCode.PROTOCOL, "Chỉ nhận thông điệp văn bản JSON"), 1003)
        if len(text) > MAX_WS_MESSAGE_BYTES or len(text.encode()) > MAX_WS_MESSAGE_BYTES:
            raise _Fatal(
                _error(ErrorCode.PAYLOAD_TOO_LARGE, f"Vượt {MAX_WS_MESSAGE_BYTES} byte"), 1009
            )
        return str(text)

    async def _next_message(self) -> ClientMessage | None:
        """None: thông điệp hỏng hoặc hết giờ đã được xử lý, đọc tiếp."""
        watched = self._session if self._session and not self._session.ending else None
        limit = self._settings.ws_session_idle_s if watched else self._settings.ws_connection_idle_s
        try:
            async with asyncio.timeout(limit):
                text = await self._receive()
        except TimeoutError:
            if watched is None and self._session is None:
                raise _Fatal(_error(ErrorCode.TIMEOUT, "Kết nối nhàn rỗi quá lâu"), 1000) from None
            if watched is not None and not watched.closed:
                await self._fail(_error(ErrorCode.TIMEOUT, "Phiên không nhận được frame"))
            return None
        try:
            return CLIENT_MESSAGE.validate_json(text)
        except ValidationError as error:
            await self._fail(validation_failure(error).error)
            return None

    async def _start(self, engine: Engine, message: Start) -> None:
        session_id = message.session_id
        if session_id in self._recent:
            await self._fail(_error(ErrorCode.PROTOCOL, "session_id đã dùng"), session_id)
            return
        if self._session is not None and self._session.session_id == session_id:
            await self._fail(_error(ErrorCode.PROTOCOL, "Phiên đã start"))
            return
        refusal = None
        if self._session is not None:
            refusal = _error(ErrorCode.PROTOCOL, "Phiên trước chưa đóng")
        elif self._limits.sessions >= self._settings.ws_max_sessions:
            refusal = _error(ErrorCode.SESSION_LIMIT, "Quá số phiên cho phép")
        if refusal is not None:
            self._recent.append(session_id)
            await self._fail(refusal, session_id)
            await self._send(
                Closed(
                    session_id=session_id, reason="error", segments=0, frames=0, missing_frames=0
                )
            )
            return
        assert engine.segmenter_factory is not None
        session = _Session(
            session_id=session_id,
            width=message.width,
            height=message.height,
            segmenter=engine.segmenter_factory(
                engine.manifest.segmentation, message.width, message.height
            ),
            backlog=_Backlog(self._settings.ws_backlog_frames, self._metrics),
            opened_at=time.monotonic(),
        )
        self._session = session
        self._limits.sessions += 1
        self._metrics.ws_sessions.inc()
        session.worker = asyncio.create_task(self._work(engine, session))

    async def _in_session(self, message: Frames | End | Cancel | Reset) -> None:
        session = self._session
        if session is None or message.session_id != session.session_id:
            if message.session_id not in self._recent:
                await self._fail(_error(ErrorCode.PROTOCOL, "Phiên chưa start"), message.session_id)
            return
        if isinstance(message, Cancel):
            await self._close_session(session, "cancel")
            return
        if session.ending:
            await self._fail(_error(ErrorCode.PROTOCOL, "Phiên đã end"))
            return
        work = _Work(type(message), time.perf_counter())
        if isinstance(message, Frames):
            error = self._accept_frames(session, message.frames)
            if error is not None:
                await self._fail(error)
                return
            work.frames = message.frames
        session.ending = isinstance(message, End)
        if not await session.backlog.put(work, self._settings.ws_backlog_wait_s):
            await self._fail(
                _error(ErrorCode.BUFFER_OVERFLOW, "Server xử lý không kịp, phiên bị dừng")
            )

    def _accept_frames(self, session: _Session, frames: list[Frame]) -> ApiError | None:
        try:
            check_order(frames, session.last_seq, session.last_t_ms)
        except ValueError as error:
            return _error(ErrorCode.INVALID_PAYLOAD, str(error))
        if session.frames + len(frames) > MAX_SESSION_FRAMES:
            return _error(ErrorCode.SESSION_LIMIT, f"Phiên vượt {MAX_SESSION_FRAMES} frame")
        missing = frames[-1].seq - session.last_seq - len(frames)
        session.frames += len(frames)
        session.missing += missing
        session.last_seq, session.last_t_ms = frames[-1].seq, frames[-1].t_ms
        self._metrics.frames.labels("ws").inc(len(frames))
        self._metrics.frames_missing.labels("ws").inc(missing)
        return None

    # --- worker của phiên ---

    async def _work(self, engine: Engine, session: _Session) -> None:
        try:
            await self._process(engine, session)
        except ApiFailure as failure:
            closing = failure.error
        except WebSocketDisconnect:
            return  # vòng đọc tự thấy mất kết nối và dọn phiên
        except Exception:
            log("ws_session_error", level=40, exc_info=True, connection=self._id)
            closing = _error(ErrorCode.INTERNAL, "Lỗi nội bộ")
        else:
            return
        with contextlib.suppress(WebSocketDisconnect):
            await self._close_session(session, "error", closing)

    async def _process(self, engine: Engine, session: _Session) -> None:
        def push(frames: list[Frame]) -> list[Segment]:
            return session.segmenter.push(decode_frames(frames, session.width, session.height))

        while True:
            work = await session.backlog.get()
            if work.kind is Reset:
                await engine.run(session.segmenter.reset)
                continue
            segments = (
                await engine.run(session.segmenter.flush)
                if work.kind is End
                else await engine.run(push, work.frames)
            )
            for segment in segments:
                result = await engine.recognize(
                    segment.sequence,
                    transport="ws",
                    session_id=session.session_id,
                    segment_id=segment.segment_id,
                    received_at=work.received_at,
                    wait_ms=max(0, segment.decided_t_ms - int(segment.sequence.t_ms[-1])),
                )
                session.segments += 1
                await self._send(SegmentEvent(result=result))
            if work.kind is End:
                await self._close_session(session, "end")
                return
            session.backlog.done(work)

    # --- đóng phiên, gửi ---

    async def _fail(self, error: ApiError, session_id: str | None = None) -> None:
        """Lỗi không fatal. Không chỉ rõ session_id thì tính cho phiên đang mở và đóng phiên đó."""
        if session_id is None and self._session is not None:
            await self._close_session(self._session, "error", error)
            return
        self._metrics.errors.labels("ws", error.code.value).inc()
        self._soft_errors += 1
        if self._soft_errors > MAX_SOFT_ERRORS:
            raise _Fatal(_error(ErrorCode.PROTOCOL, "Quá nhiều lỗi trên một kết nối"))
        await self._send(ErrorEvent(session_id=session_id, error=error))

    async def _close_session(
        self, session: _Session, reason: str, error: ApiError | None = None
    ) -> None:
        """Gọi được từ vòng đọc lẫn worker; bên đến sau không làm gì."""
        if session.closed:
            return
        # Cập nhật trạng thái xong mới await: không để lại số đếm lệch nếu bị huỷ giữa chừng.
        session.closed = True
        session.backlog.close()
        self._recent.append(session.session_id)
        self._session = None
        self._limits.sessions -= 1
        self._metrics.ws_sessions.dec()
        self._metrics.ws_sessions_closed.labels(reason).inc()
        worker = session.worker
        if worker is not None and worker is not asyncio.current_task():
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
        log(
            "ws_session_closed",
            connection=self._id,
            reason=reason,
            error=error.code.value if error else None,
            frames=session.frames,
            missing_frames=session.missing,
            segments=session.segments,
            seconds=round(time.monotonic() - session.opened_at, 1),
        )
        if reason == "disconnect":
            return
        if error is not None:
            self._metrics.errors.labels("ws", error.code.value).inc()
            await self._send(ErrorEvent(session_id=session.session_id, error=error))
        await self._send(
            Closed.model_validate(
                {
                    "session_id": session.session_id,
                    "reason": reason,
                    "segments": session.segments,
                    "frames": session.frames,
                    "missing_frames": session.missing,
                }
            )
        )

    async def _send(self, message: ServerMessage) -> None:
        try:
            async with asyncio.timeout(self._settings.ws_send_timeout_s), self._send_lock:
                await self._ws.send_text(message.model_dump_json())
        except TimeoutError:
            # Client không đọc: coi như mất kết nối, dừng cả vòng đọc.
            self._lost = True
            if self._main is not None and self._main is not asyncio.current_task():
                self._main.cancel()
            raise WebSocketDisconnect(1006) from None
        except RuntimeError:  # starlette: gửi sau khi socket đã đóng
            raise WebSocketDisconnect(1006) from None

    async def _close_fatal(self, fatal: _Fatal) -> None:
        if self._session is None:
            self._metrics.errors.labels("ws", fatal.error.code.value).inc()
        log("ws_fatal", connection=self._id, error=fatal.error.code.value)
        try:
            if self._session is not None:
                await self._close_session(self._session, "error", fatal.error)
            await self._send(ErrorEvent(fatal=True, error=fatal.error))
            async with asyncio.timeout(self._settings.ws_send_timeout_s):
                await self._ws.close(fatal.close_code)
        except (WebSocketDisconnect, TimeoutError, RuntimeError):
            pass
