"""Mạng không phụ thuộc Qt: một luồng asyncio, REST qua httpx. Huỷ có tác dụng ngay."""

import asyncio
import threading
from collections.abc import Callable, Coroutine
from concurrent.futures import Future
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx
from pydantic import BaseModel, ValidationError

from apps.desktop.config import Settings
from signora.contracts.lookup import LookupRequest, LookupResponse
from signora.contracts.results import (
    CLIENT_VERSION,
    ApiError,
    ErrorCode,
    SegmentResult,
    VersionInfo,
    incompatibilities,
)
from signora.contracts.sequence import MAX_REST_BODY_BYTES, KeypointSequence

MAX_MEDIA_BYTES = 100_000_000

MESSAGES = {
    ErrorCode.INVALID_PAYLOAD: "API từ chối dữ liệu gửi lên.",
    ErrorCode.PAYLOAD_TOO_LARGE: "Đoạn quá dài so với giới hạn của API.",
    ErrorCode.INCOMPATIBLE: "App và API không cùng phiên bản.",
    ErrorCode.NOT_READY: "API đang chạy nhưng chưa nạp xong mô hình.",
    ErrorCode.NOT_FOUND: "API không có dữ liệu này.",
    ErrorCode.BUFFER_OVERFLOW: "API nhận không kịp, phiên bị dừng.",
    ErrorCode.SESSION_LIMIT: "API đã đạt giới hạn phiên.",
    ErrorCode.PROTOCOL: "App và API trao đổi sai thứ tự.",
    ErrorCode.TIMEOUT: "API xử lý quá thời hạn.",
    ErrorCode.INTERNAL: "API gặp lỗi nội bộ.",
}

SLOW = "API không phản hồi kịp. Hãy thử lại."


class ClientError(Exception):
    """Lỗi đã có câu tiếng Việt để hiện cho người dùng."""

    def __init__(self, message: str, *, code: ErrorCode | None = None, detail: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.detail = detail

    @classmethod
    def from_api(cls, error: ApiError) -> "ClientError":
        detail = "; ".join([error.message, *error.details])
        return cls(MESSAGES[error.code], code=error.code, detail=detail)


class Network:
    """Luồng asyncio dùng chung cho REST và WebSocket. close() huỷ mọi việc rồi chờ luồng dừng."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, name="signora-net", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()
        self.loop.close()

    def submit[T](self, work: Coroutine[Any, Any, T]) -> Future[T]:
        return asyncio.run_coroutine_threadsafe(work, self.loop)

    def call(self, function: Callable[..., object], *args: object) -> None:
        if not self.loop.is_closed():
            self.loop.call_soon_threadsafe(function, *args)

    async def _cancel_all(self) -> None:
        tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def close(self, timeout: float = 5.0) -> bool:
        if self._thread.is_alive():
            try:
                self.submit(self._cancel_all()).result(timeout)
            finally:
                self.loop.call_soon_threadsafe(self.loop.stop)
                self._thread.join(timeout)
        return not self._thread.is_alive()


def check_compatible(info: VersionInfo, schema_version: str, extractor_version: str) -> list[str]:
    return incompatibilities(
        info,
        client_version=CLIENT_VERSION,
        schema_version=schema_version,
        extractor_version=extractor_version,
    )


class ApiClient:
    """Mỗi hàm là coroutine chạy trên Network; lỗi luôn ở dạng ClientError."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._base = settings.api_url.rstrip("/") + "/"
        self._http: httpx.AsyncClient | None = None

    def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            # trust_env=False: proxy hệ thống không được chen vào kết nối tới API local.
            self._http = httpx.AsyncClient(
                base_url=self._base,
                trust_env=False,
                timeout=httpx.Timeout(
                    self._settings.request_timeout_s, connect=self._settings.connect_timeout_s
                ),
            )
        return self._http

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    async def _request(self, method: str, path: str, body: str | None = None) -> bytes:
        headers = {"content-type": "application/json"} if body is not None else {}
        try:
            async with (
                asyncio.timeout(self._settings.request_timeout_s),
                self._client().stream(method, path, content=body, headers=headers) as response,
            ):
                chunks, size = [], 0
                async for chunk in response.aiter_bytes():
                    size += len(chunk)
                    if size > MAX_MEDIA_BYTES:
                        raise ClientError("Tệp API trả về quá lớn.")
                    chunks.append(chunk)
        except httpx.HTTPError as error:
            if isinstance(error, httpx.TimeoutException) and not isinstance(
                error, httpx.ConnectTimeout
            ):
                raise ClientError(SLOW) from error
            raise ClientError(
                f"Không kết nối được API tại {self._settings.api_url}.", detail=str(error)
            ) from error
        except TimeoutError as error:
            raise ClientError(SLOW) from error
        content = b"".join(chunks)
        if response.is_success:
            return content
        try:
            raise ClientError.from_api(ApiError.model_validate_json(content))
        except ValidationError:
            raise ClientError(f"API trả lỗi HTTP {response.status_code}.") from None

    async def _model[M: BaseModel](
        self, model: type[M], method: str, path: str, body: str | None = None
    ) -> M:
        content = await self._request(method, path, body)
        try:
            return model.model_validate_json(content)
        except ValidationError as error:
            raise ClientError(
                "API trả dữ liệu không đúng hợp đồng.", detail=f"{error.error_count()} lỗi"
            ) from error

    async def version(self) -> VersionInfo:
        return await self._model(VersionInfo, "GET", "v1/version")

    async def recognize(self, sequence: KeypointSequence, bundle_version: str) -> SegmentResult:
        body = sequence.model_dump_json()
        if len(body) > MAX_REST_BODY_BYTES:
            raise ClientError(MESSAGES[ErrorCode.PAYLOAD_TOO_LARGE])
        result = await self._model(SegmentResult, "POST", "v1/recognize", body)
        if result.bundle_version != bundle_version:
            raise ClientError(
                "API vừa đổi mô hình. Hãy kiểm tra lại kết nối rồi làm lại.",
                code=ErrorCode.INCOMPATIBLE,
            )
        return result

    async def lookup(self, text: str) -> LookupResponse:
        body = LookupRequest(text=text).model_dump_json()
        return await self._model(LookupResponse, "POST", "v1/lookup", body)

    async def media(self, url: str) -> bytes:
        """Tải clip hoặc ảnh minh hoạ vào bộ nhớ: không có tệp tạm phải dọn."""
        target = urljoin(self._base, url)
        if urlsplit(target)[:2] != urlsplit(self._base)[:2]:
            raise ClientError("Chỉ phát dữ liệu từ API local, đường dẫn này bị chặn.")
        return await self._request("GET", target)
