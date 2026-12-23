"""Client WebSocket /v1/stream: mỗi phiên một kết nối, hàng đợi có trần, không phụ thuộc Qt."""

import asyncio
import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import dataclass

from pydantic import ValidationError
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import WebSocketException

from apps.desktop.config import Settings
from apps.desktop.net import ClientError, Network
from signora.contracts.results import ApiError, ErrorCode, SegmentResult
from signora.contracts.sequence import MAX_CHUNK_FRAMES, MAX_WS_MESSAGE_BYTES, Frame
from signora.contracts.stream import (
    SERVER_MESSAGE,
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
    ServerMessage,
    Start,
)

MAX_PENDING_FRAMES = 300  # khoảng 10 giây ở 30 fps
BATCH_S = 0.05


@dataclass(frozen=True, slots=True)
class Opened:
    pass


@dataclass(frozen=True, slots=True)
class Notice:
    """Lỗi không làm dừng phiên."""

    error: ClientError


@dataclass(frozen=True, slots=True)
class Failed:
    error: ClientError


type StreamEvent = Opened | SegmentResult | Notice | Failed | Closed
type Outgoing = Frame | End | Cancel | Reset


class StreamSession:
    """Bắt đầu ngay khi tạo. on_event được gọi trên luồng mạng; sau cancel() không gọi nữa.

    Khi hàng đợi đầy thì bỏ frame mới: seq nhảy cóc nên server biết có khoảng trống.
    """

    def __init__(
        self,
        network: Network,
        settings: Settings,
        hello: Hello,
        start: Start,
        on_event: Callable[[StreamEvent], None],
    ) -> None:
        self._network = network
        self._settings = settings
        self._hello = hello
        self._start = start
        self._on_event = on_event
        self._lock = threading.Lock()
        self._outgoing: deque[Outgoing] = deque()
        self._pending = 0
        self._wake = asyncio.Event()
        self._silent = False
        self._ending = False
        self.dropped = 0
        self._future: Future[None] = network.submit(self._run())

    @property
    def session_id(self) -> str:
        return self._start.session_id

    def push(self, frame: Frame) -> bool:
        with self._lock:
            if self._ending:
                return False
            if self._pending >= MAX_PENDING_FRAMES:
                self.dropped += 1
                return False
            self._pending += 1
            self._outgoing.append(frame)
        self._network.call(self._wake.set)
        return True

    def end(self) -> None:
        self._command(End(session_id=self.session_id), last=True)

    def reset(self) -> None:
        self._command(Reset(session_id=self.session_id))

    def cancel(self) -> None:
        self._silent = True
        with self._lock:
            self._outgoing.clear()
            self._ending = False
        self._command(Cancel(session_id=self.session_id), last=True)

    @property
    def closed(self) -> bool:
        return self._future.done()

    def wait(self, timeout: float) -> None:
        """Chờ phiên đóng hẳn (dùng khi thoát app và trong test)."""
        with suppress(Exception):
            self._future.result(timeout)

    def _command(self, message: End | Cancel | Reset, *, last: bool = False) -> None:
        with self._lock:
            if self._ending:
                return
            self._ending = last
            self._outgoing.append(message)
        self._network.call(self._wake.set)

    def _emit(self, event: StreamEvent) -> None:
        if not self._silent:
            self._on_event(event)

    async def _run(self) -> None:
        try:
            await self._session()
        except ClientError as error:
            self._emit(Failed(error))
        except (OSError, TimeoutError, WebSocketException) as error:
            message = "Mất kết nối với API. Các thẻ đã có vẫn được giữ, bấm Bắt đầu để nối lại."
            self._emit(Failed(ClientError(message, detail=type(error).__name__)))
        except ValidationError:
            self._emit(Failed(ClientError("API trả dữ liệu không đúng hợp đồng.")))

    async def _session(self) -> None:
        async with connect(
            self._settings.stream_url,
            open_timeout=self._settings.connect_timeout_s,
            close_timeout=1,
            max_size=MAX_WS_MESSAGE_BYTES,
            proxy=None,
        ) as socket:
            await socket.send(self._hello.model_dump_json())
            async with asyncio.timeout(self._settings.connect_timeout_s):
                reply = SERVER_MESSAGE.validate_json(await socket.recv())
            self._check_reply(reply)
            await socket.send(self._start.model_dump_json())
            self._emit(Opened())
            sender = asyncio.create_task(self._send(socket))
            receiver = asyncio.create_task(self._receive(socket))
            try:
                await asyncio.wait({sender, receiver}, return_when=asyncio.FIRST_COMPLETED)
                if not receiver.done() and sender.exception():
                    # Server đóng kết nối thường kèm lý do ở phía nhận: ưu tiên báo lý do đó.
                    await asyncio.wait({receiver}, timeout=0.5)
                if not receiver.done():
                    sender.result()
                    try:
                        async with asyncio.timeout(self._settings.stream_close_timeout_s):
                            await asyncio.shield(receiver)
                    except TimeoutError:
                        raise ClientError(
                            "API không kết thúc phiên đúng hạn.", code=ErrorCode.TIMEOUT
                        ) from None
                receiver.result()
            finally:
                sender.cancel()
                receiver.cancel()
                await asyncio.gather(sender, receiver, return_exceptions=True)

    def _check_reply(self, reply: ServerMessage) -> None:
        if isinstance(reply, ErrorEvent):
            raise ClientError.from_api(reply.error)
        if isinstance(reply, Incompatible):
            raise ClientError(
                "App và API không cùng phiên bản.",
                code=ErrorCode.INCOMPATIBLE,
                detail="; ".join(reply.reasons),
            )
        if not isinstance(reply, HelloAck):
            raise ClientError("API trao đổi sai thứ tự.", code=ErrorCode.PROTOCOL)
        expected = self._hello.expected_bundle_version
        if expected is not None and reply.version.bundle_version != expected:
            raise ClientError(
                "API vừa đổi mô hình. Hãy kiểm tra lại kết nối.", code=ErrorCode.INCOMPATIBLE
            )

    async def _send(self, socket: ClientConnection) -> None:
        while True:
            await self._wake.wait()
            self._wake.clear()
            with self._lock:
                batch = list(self._outgoing)
                self._outgoing.clear()
                self._pending = 0
            frames: list[Frame] = []
            for item in batch:
                if isinstance(item, Frame):
                    frames.append(item)
                    if len(frames) == MAX_CHUNK_FRAMES:
                        await self._send_frames(socket, frames)
                    continue
                await self._send_frames(socket, frames)
                await socket.send(item.model_dump_json())
                if not isinstance(item, Reset):
                    return
            await self._send_frames(socket, frames)
            await asyncio.sleep(BATCH_S)  # gom vài frame một chunk

    async def _send_frames(self, socket: ClientConnection, frames: list[Frame]) -> None:
        if frames:
            message = Frames(session_id=self.session_id, frames=list(frames))
            await socket.send(message.model_dump_json())
            frames.clear()

    async def _receive(self, socket: ClientConnection) -> None:
        last_error: ApiError | None = None
        while True:
            message = SERVER_MESSAGE.validate_json(await socket.recv())
            match message:
                case SegmentEvent(result=result) if result.session_id == self.session_id:
                    self._emit(result)
                case ErrorEvent(fatal=True, error=error):
                    raise ClientError.from_api(error)
                case ErrorEvent(error=error):
                    last_error = error
                    self._emit(Notice(ClientError.from_api(error)))
                case Closed(reason="error"):  # lý do nằm ở ErrorEvent gửi ngay trước đó
                    if last_error is None:
                        raise ClientError("API dừng phiên vì lỗi.")
                    raise ClientError.from_api(last_error)
                case Closed(session_id=session_id) if session_id == self.session_id:
                    self._emit(message)
                    return
                case _:
                    pass
