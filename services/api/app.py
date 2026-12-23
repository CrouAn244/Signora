"""Ghép API: create_app nhận sẵn recognizer/lookup để test dùng bản giả; bản thật ở main.py."""

import time
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, FastAPI, Request, Response, WebSocket
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from services.api.engine import BundleRejected, Engine, SegmenterFactory
from services.api.errors import ApiFailure, describe, error_response, validation_failure
from services.api.gate import Gate
from services.api.logs import log
from services.api.metrics import Metrics
from services.api.settings import Settings
from services.api.stream import StreamConnection, StreamLimits
from signora.contracts.interfaces import Recognizer
from signora.contracts.results import (
    API_VERSION,
    ApiError,
    ErrorCode,
    SegmentResult,
    VersionInfo,
)
from signora.contracts.sequence import (
    MAX_REST_BODY_BYTES,
    KeypointArrays,
    KeypointSequence,
    decode_frames,
)

RECOGNIZE_PATH = "/v1/recognize"
SCHEMAS = "#/components/schemas/"
ReadinessCheck = Callable[[], str | None]  # None: tốt; chuỗi: lý do hỏng


def create_app(
    settings: Settings,
    recognizer: Recognizer | None = None,
    *,
    segmenter_factory: SegmenterFactory | None = None,
    routers: Iterable[APIRouter] = (),
    checks: dict[str, ReadinessCheck] | None = None,
    bundle_error: str | None = None,
) -> FastAPI:
    """recognizer None: API vẫn chạy để /readyz nêu bundle_error, nhận diện trả not_ready.

    checks: kiểm phụ thuộc ngoài bundle (database...), gọi trong threadpool ở mỗi lần /readyz.
    """
    metrics = Metrics()
    limits = StreamLimits()
    engine: Engine | None = None
    problem: str | None = bundle_error or "chưa cấu hình bundle"
    if recognizer is not None:
        try:
            engine = Engine(settings, recognizer, segmenter_factory, metrics)
            problem = "chưa chạy thử suy luận"
        except BundleRejected as error:
            problem = str(error)
    dependency_checks = checks or {}
    pending = 0

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        nonlocal problem
        if engine is not None:
            try:
                await run_in_threadpool(engine.warm_up)
                problem = None
            except Exception:
                log("warm_up_failed", level=40, exc_info=True)
                problem = "suy luận thử bị lỗi"
        log(
            "startup",
            bundle_version=engine.manifest.bundle_version if engine else None,
            model_role=engine.manifest.model_role if engine else None,
            bundle_problem=problem,
        )
        yield
        if engine is not None:
            engine.close()

    app = FastAPI(
        title="Signora API",
        version=API_VERSION,
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
        # Chỉ là mô tả: mọi lỗi đều có thân ApiError, không phải HTTPValidationError mặc định.
        responses={"default": {"model": ApiError, "description": "Lỗi"}},
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )
    app.add_middleware(
        Gate, settings=settings, metrics=metrics, body_limits={RECOGNIZE_PATH: MAX_REST_BODY_BYTES}
    )
    app.state.metrics = metrics

    def active_engine() -> Engine:
        if engine is None or problem is not None:
            raise ApiFailure(ErrorCode.NOT_READY, "API chưa sẵn sàng nhận diện", ["bundle"])
        return engine

    @app.exception_handler(ApiFailure)
    async def on_failure(_: Request, failure: ApiFailure) -> JSONResponse:
        metrics.errors.labels("rest", failure.error.code.value).inc()
        return error_response(failure.error, failure.status)

    @app.exception_handler(RequestValidationError)
    async def on_invalid(_: Request, error: RequestValidationError) -> JSONResponse:
        metrics.errors.labels("rest", ErrorCode.INVALID_PAYLOAD.value).inc()
        body = ApiError(
            code=ErrorCode.INVALID_PAYLOAD,
            message="Dữ liệu không đúng hợp đồng",
            details=describe(list(error.errors())),
        )
        return error_response(body, 422)

    @app.exception_handler(HTTPException)
    async def on_http_error(_: Request, error: HTTPException) -> JSONResponse:
        # 400 là FastAPI không đọc được body, ví dụ sai UTF-8.
        known = {400: ErrorCode.INVALID_PAYLOAD, 404: ErrorCode.NOT_FOUND}
        default = ErrorCode.INTERNAL if error.status_code >= 500 else ErrorCode.PROTOCOL
        code = known.get(error.status_code, default)
        metrics.errors.labels("rest", code.value).inc()
        response = error_response(ApiError(code=code, message=str(error.detail)), error.status_code)
        response.headers.update(error.headers or {})
        return response

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> dict[str, object]:
        results = {"bundle": problem}
        for name, check in dependency_checks.items():
            results[name] = await run_in_threadpool(check)
        for name, failure in results.items():
            metrics.ready.labels(name).set(failure is None)
        failed = [f"{name}: {failure}" for name, failure in results.items() if failure is not None]
        if failed:
            raise ApiFailure(ErrorCode.NOT_READY, "Chưa sẵn sàng", failed)
        return {"status": "ready", "checks": sorted(results)}

    @app.get("/metrics")
    async def prometheus() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/version")
    async def version() -> VersionInfo:
        return active_engine().version

    # Thân yêu cầu được đọc và giải mã trong threadpool nên FastAPI không tự suy ra schema.
    @app.post(
        RECOGNIZE_PATH,
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {"application/json": {"schema": {"$ref": f"{SCHEMAS}KeypointSequence"}}},
            }
        },
    )
    async def recognize(request: Request) -> SegmentResult:
        nonlocal pending
        current = active_engine()
        if pending >= settings.max_pending_requests:
            raise ApiFailure(ErrorCode.SESSION_LIMIT, "Quá nhiều lượt nhận diện đang chờ")
        pending += 1
        try:
            received_at = time.perf_counter()
            arrays, missing = await current.run(
                _parse_sequence, await request.body(), current.version.extractor_version
            )
            metrics.stage_seconds.labels("rest", "decode").observe(
                time.perf_counter() - received_at
            )
            metrics.frames.labels("rest").inc(len(arrays))
            metrics.frames_missing.labels("rest").inc(missing)
            return await current.recognize(
                arrays,
                transport="rest",
                session_id=f"rest-{uuid4().hex}",
                segment_id=0,
                received_at=received_at,
            )
        finally:
            pending -= 1

    @app.websocket("/v1/stream")
    async def stream(ws: WebSocket) -> None:
        ready = engine if problem is None else None
        await StreamConnection(ws, ready, settings, metrics, limits).run()

    for router in routers:
        app.include_router(router)

    def openapi() -> dict[str, Any]:
        if app.openapi_schema is None:
            body = KeypointSequence.model_json_schema(ref_template=SCHEMAS + "{model}")
            known = FastAPI.openapi(app)["components"]["schemas"]
            known.update(body.pop("$defs"), KeypointSequence=body)
        assert app.openapi_schema is not None
        return app.openapi_schema

    app.openapi = openapi  # type: ignore[method-assign]
    return app


def _parse_sequence(body: bytes, extractor_version: str) -> tuple[KeypointArrays, int]:
    """Chạy trong threadpool: giải mã 900 frame mất hàng chục mili giây."""
    try:
        sequence = KeypointSequence.model_validate_json(body)
    except ValidationError as error:
        raise validation_failure(error) from None
    if sequence.extractor_version != extractor_version:
        raise ApiFailure(
            ErrorCode.INCOMPATIBLE,
            "Bộ trích keypoint không khớp bundle",
            [f"API cần extractor_version={extractor_version}"],
        )
    frames = sequence.frames
    missing = frames[-1].seq - frames[0].seq + 1 - len(frames)
    return decode_frames(frames, sequence.width, sequence.height), missing
