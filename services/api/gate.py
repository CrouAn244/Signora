"""Middleware ngoài cùng: Host/Origin, trần byte body, log + metrics, chặn lỗi thoát ra ngoài."""

import asyncio
import time
from collections.abc import Mapping
from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from services.api.errors import ApiFailure, error_response
from services.api.logs import log
from services.api.metrics import Metrics
from services.api.settings import Settings, is_loopback
from signora.contracts.results import ApiError, ErrorCode

DEFAULT_BODY_BYTES = 16_384


class _ClientGone(Exception):
    pass


def host_allowed(host: str, internal: frozenset[str]) -> bool:
    try:
        name = urlsplit(f"//{host}").hostname or ""
    except ValueError:
        return False
    return is_loopback(name) or name in internal


def origin_allowed(origin: str | None, host: str) -> bool:
    """App desktop không gửi Origin. Trang web chỉ được gọi khi cùng gốc với API."""
    return origin is None or origin in (f"http://{host}", f"https://{host}")


class Gate:
    def __init__(
        self,
        app: ASGIApp,
        *,
        settings: Settings,
        metrics: Metrics,
        body_limits: Mapping[str, int],
    ) -> None:
        self.app = app
        self.settings = settings
        self.metrics = metrics
        self.body_limits = body_limits

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        hosts = headers.getlist("host")
        host = hosts[0] if len(hosts) == 1 else ""
        allowed = host_allowed(host, self.settings.internal_hosts) and origin_allowed(
            headers.get("origin"), host
        )
        if scope["type"] == "websocket":
            if allowed:
                await self.app(scope, receive, send)
            else:
                log("ws_rejected", reason="host_or_origin")
                await send({"type": "websocket.close", "code": 1008, "reason": ""})
            return
        await self._http(scope, receive, send, headers, allowed)

    async def _http(
        self, scope: Scope, receive: Receive, send: Send, headers: Headers, allowed: bool
    ) -> None:
        started = time.perf_counter()
        status = 0

        async def tracked_send(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            if not allowed:
                raise ApiFailure(ErrorCode.PROTOCOL, "Host hoặc Origin bị chặn", status=403)
            limit = self.body_limits.get(scope["path"], DEFAULT_BODY_BYTES)
            body = await self._read_body(receive, headers, limit)
            await self.app(scope, _replay(body, receive), tracked_send)
        except _ClientGone:
            status = 499
        except ApiFailure as failure:
            self.metrics.errors.labels("rest", failure.error.code.value).inc()
            await error_response(failure.error, failure.status)(scope, receive, tracked_send)
        except Exception:
            log("http_error", level=40, exc_info=True)
            self.metrics.errors.labels("rest", ErrorCode.INTERNAL.value).inc()
            if status:
                raise  # đã gửi header: chỉ còn cách để server cắt kết nối
            internal = ApiError(code=ErrorCode.INTERNAL, message="Lỗi nội bộ")
            await error_response(internal, 500)(scope, receive, tracked_send)
        finally:
            route = getattr(scope.get("route"), "path", "unmatched")
            seconds = time.perf_counter() - started
            self.metrics.http_requests.labels(route, str(status)).inc()
            self.metrics.http_seconds.labels(route).observe(seconds)
            if route not in ("/healthz", "/metrics") or status >= 400:
                log("http", route=route, status=status, ms=round(seconds * 1000, 1))

    async def _read_body(self, receive: Receive, headers: Headers, limit: int) -> bytes:
        """Đếm byte thật nên chunked hay Content-Length khai sai đều bị chặn trước khi parse."""
        too_large = ApiFailure(ErrorCode.PAYLOAD_TOO_LARGE, f"Body vượt {limit} byte")
        declared = headers.get("content-length", "")
        if declared.isdecimal() and int(declared) > limit:
            raise too_large
        body = bytearray()
        try:
            async with asyncio.timeout(self.settings.body_timeout_s):
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        raise _ClientGone
                    body += message.get("body", b"")
                    if len(body) > limit:
                        raise too_large
                    if not message.get("more_body", False):
                        return bytes(body)
        except TimeoutError as error:
            raise ApiFailure(ErrorCode.TIMEOUT, "Gửi body quá chậm", status=408) from error


def _replay(body: bytes, receive: Receive) -> Receive:
    sent = False

    async def replay() -> Message:
        nonlocal sent
        if sent:
            return await receive()
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    return replay
