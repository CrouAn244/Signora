import io
import json
import logging
import re
import socket
import sys
import threading
from base64 import b64encode
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import APIRouter, FastAPI
from pydantic import BaseModel, ValidationError
from starlette.testclient import TestClient

from services.api.__main__ import build_app
from services.api.app import create_app
from services.api.logs import JsonFormatter
from services.api.settings import Settings
from signora.contracts.results import ApiError, ErrorCode, SegmentResult, VersionInfo
from signora.contracts.sequence import MAX_REST_BODY_BYTES, MAX_REST_FRAMES, KeypointSequence
from tests.api.support import (
    EXTRACTOR,
    FakeRecognizer,
    FakeSegmenter,
    make_app,
    make_manifest,
    metric,
    parse_logs,
    rest_body,
    serve,
    signs,
    wait_until,
)

WORD = signs((20, 0.4, 0.9))


def client_for(app: FastAPI) -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1:8000")


def error_of(response: Any, status: int) -> ApiError:
    assert response.status_code == status, response.text
    return ApiError.model_validate_json(response.content)


@pytest.fixture
def logs() -> Iterator[io.StringIO]:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.addHandler(handler)
    clients = [logging.getLogger(name) for name in ("httpx", "httpx2")]
    for client in clients:  # log của TestClient, không phải của API
        client.disabled = True
    previous = root.level
    root.setLevel(logging.INFO)
    yield stream
    for client in clients:
        client.disabled = False
    root.setLevel(previous)
    root.removeHandler(handler)


def test_version_and_recognize_accepted() -> None:
    recognizer = FakeRecognizer()
    app = make_app(recognizer)
    with client_for(app) as client:
        version = VersionInfo.model_validate_json(client.get("/v1/version").content)
        assert (version.bundle_version, version.extractor_version) == ("fake-1", EXTRACTOR)
        response = client.post("/v1/recognize", json=rest_body(WORD))
        result = SegmentResult.model_validate_json(response.content)
    assert (result.status, result.label_vi, result.label_id) == ("accepted", "nhãn 1", 1)
    assert (result.t_start_ms, result.t_end_ms) == (0, int(WORD.t_ms[-1]))
    assert result.timing.infer_ms == 2 and result.timing.total_ms > 0
    seen = recognizer.seen[-1]
    assert (seen.points == WORD.points).all() and (seen.mask == WORD.mask).all()
    assert metric(app, "signora_segments_total", transport="rest", status="accepted") == 1
    assert metric(app, "signora_http_requests_total", route="/v1/recognize", status="200") == 1


def test_uncertain_and_invalid_input_follow_contract() -> None:
    with client_for(make_app()) as client:
        uncertain = client.post("/v1/recognize", json=rest_body(signs((20, 0.1, 0.2)))).json()
        short = client.post("/v1/recognize", json=rest_body(WORD.slice(0, 2))).json()
    assert uncertain["status"] == "uncertain" and uncertain["label_id"] is None
    assert len(uncertain["top_k"]) == 3
    assert short["status"] == "invalid_input" and short["top_k"] == [] and short["score"] is None


def test_missing_frames_counted_within_segment_only() -> None:
    app = make_app()
    body = rest_body(WORD)
    body["frames"] = body["frames"][3:10] + body["frames"][12:]
    with client_for(app) as client:
        assert client.post("/v1/recognize", json=body).status_code == 200
    assert metric(app, "signora_frames_missing_total", transport="rest") == 2


@pytest.mark.parametrize(
    ("mutate", "status", "code"),
    [
        (lambda b: b.update(extractor_version="khac"), 409, ErrorCode.INCOMPATIBLE),
        (lambda b: b.update(schema_version="kp-v2"), 422, ErrorCode.INVALID_PAYLOAD),
        (lambda b: b["frames"][1].update(points_b64="!!"), 422, ErrorCode.INVALID_PAYLOAD),
        (
            lambda b: b["frames"][1].update(points_b64=b64encode(b"\0" * 803).decode()),
            422,
            ErrorCode.INVALID_PAYLOAD,
        ),
        (
            lambda b: b["frames"][1].update(points_b64=b["frames"][1]["points_b64"] + "="),
            422,
            ErrorCode.INVALID_PAYLOAD,
        ),
        (lambda b: b["frames"].reverse(), 422, ErrorCode.INVALID_PAYLOAD),
        (lambda b: b.update(frames=[]), 422, ErrorCode.INVALID_PAYLOAD),
        (
            lambda b: b.update(frames=[b["frames"][0]] * (MAX_REST_FRAMES + 1)),
            413,
            ErrorCode.PAYLOAD_TOO_LARGE,
        ),
    ],
)
def test_bad_payload_rejected(mutate: Any, status: int, code: ErrorCode) -> None:
    recognizer = FakeRecognizer()
    body = rest_body(WORD)
    mutate(body)
    with client_for(make_app(recognizer)) as client:
        warm = len(recognizer.seen)
        assert error_of(client.post("/v1/recognize", json=body), status).code is code
    assert len(recognizer.seen) == warm


def test_openapi_describes_recognize_body_and_errors() -> None:
    app = make_app()
    with client_for(app) as client:
        document = client.get("/openapi.json").json()
        assert document == client.get("/openapi.json").json()
    operation = document["paths"]["/v1/recognize"]["post"]
    body = operation["requestBody"]
    reference = body["content"]["application/json"]["schema"]["$ref"]
    assert body["required"] and reference == "#/components/schemas/KeypointSequence"
    schemas = document["components"]["schemas"]
    expected = KeypointSequence.model_json_schema()
    assert schemas["KeypointSequence"]["required"] == expected["required"]
    assert schemas["KeypointSequence"]["properties"]["frames"]["maxItems"] == MAX_REST_FRAMES
    assert schemas["Frame"] == expected["$defs"]["Frame"]
    for item in re.findall(r'"\$ref": "([^"]+)"', json.dumps(document)):
        prefix, _, name = item.rpartition("/")
        assert prefix == "#/components/schemas" and name in schemas, item
    failure = operation["responses"]["default"]["content"]["application/json"]["schema"]
    assert failure == {"$ref": "#/components/schemas/ApiError"}
    assert "HTTPValidationError" not in schemas


@pytest.mark.parametrize("body", [b"", b"{", b"[1]", b"\xff\xfe", b"[" * 100_000])
def test_non_json_body(body: bytes) -> None:
    with client_for(make_app()) as client:
        error = error_of(client.post("/v1/recognize", content=body), 422)
    assert error.code is ErrorCode.INVALID_PAYLOAD


def test_rejected_payload_not_echoed_or_logged(logs: io.StringIO) -> None:
    body = rest_body(WORD, bi_mat_khoa="bi_mat_gia_tri")
    body["frames"][0]["points_b64"] = "BIMAT" * 10
    with client_for(make_app()) as client:
        response = client.post("/v1/recognize", json=body)
    assert response.status_code == 422
    for text in (response.text, logs.getvalue()):
        assert "BIMAT" not in text and "bi_mat" not in text


def test_logs_are_json_without_session_content(logs: io.StringIO) -> None:
    with client_for(make_app()) as client:
        client.post("/v1/recognize", json=rest_body(WORD))
        client.get("/v1/khong-co/bi-mat?text=xin+chao")
    entries = parse_logs(logs.getvalue())
    assert {"route": "/v1/recognize", "status": 200}.items() <= entries[-2].items()
    assert {"route": "unmatched", "status": 404}.items() <= entries[-1].items()
    text = logs.getvalue()
    assert "bi-mat" not in text and "xin" not in text and "nhãn 1" not in text
    assert rest_body(WORD)["frames"][0]["points_b64"][:40] not in text


def test_internal_error_hides_message(logs: io.StringIO) -> None:
    recognizer = FakeRecognizer()
    app = make_app(recognizer)
    with client_for(app) as client:
        recognizer.error = RuntimeError("bi_mat trong thong bao")
        error = error_of(client.post("/v1/recognize", json=rest_body(WORD)), 500)
        recognizer.error = None
        assert client.post("/v1/recognize", json=rest_body(WORD)).status_code == 200
    assert error.code is ErrorCode.INTERNAL
    assert "bi_mat" not in logs.getvalue() + error.model_dump_json()
    failure = next(e for e in parse_logs(logs.getvalue()) if e["event"] == "http_error")
    assert failure["error_type"] == "RuntimeError" and failure["error_at"]
    assert metric(app, "signora_errors_total", transport="rest", code="internal") == 1


def test_inference_timeout() -> None:
    recognizer = FakeRecognizer()
    with client_for(make_app(recognizer, infer_timeout_s=0.05)) as client:
        recognizer.delay_s = 0.3
        error = error_of(client.post("/v1/recognize", json=rest_body(WORD)), 504)
    assert error.code is ErrorCode.TIMEOUT


def test_too_many_pending_requests() -> None:
    recognizer = FakeRecognizer()
    with serve(make_app(recognizer, max_pending_requests=1)) as address:
        recognizer.delay_s = 0.5
        first: list[int] = []

        def post() -> int:
            return post_status(address, rest_body(WORD))

        thread = threading.Thread(target=lambda: first.append(post()))
        before = len(recognizer.seen)
        thread.start()
        wait_until(lambda: len(recognizer.seen) > before)
        assert post() == 429
        thread.join()
    assert first == [200]


def post_status(address: str, body: dict[str, Any]) -> int:

    return httpx.post(f"http://{address}/v1/recognize", json=body, trust_env=False).status_code


# --- trần byte ---


def raw_http(address: str, *parts: bytes) -> bytes:
    host, port = address.split(":")
    with socket.create_connection((host, int(port)), timeout=5) as sock:
        try:
            for part in parts:
                sock.sendall(part)
        except OSError:
            pass  # server đã cắt kết nối
        data = b""
        try:
            while piece := sock.recv(65_536):
                data += piece
        except OSError:
            pass
    return data


def test_declared_length_over_limit_rejected_without_reading_body() -> None:
    with serve(make_app()) as address:
        reply = raw_http(
            address,
            b"POST /v1/recognize HTTP/1.1\r\nHost: localhost\r\n"
            b"Content-Length: %d\r\n\r\n" % (MAX_REST_BODY_BYTES + 1),
        )
    assert reply.startswith(b"HTTP/1.1 413") and b"payload_too_large" in reply


@pytest.mark.parametrize(("path", "limit"), [("/v1/recognize", MAX_REST_BODY_BYTES), ("/x", 16384)])
def test_chunked_body_counted_by_real_bytes(path: str, limit: int) -> None:
    piece = b" " * 16_000
    chunk = b"%x\r\n%s\r\n" % (len(piece), piece)
    with serve(make_app()) as address:
        reply = raw_http(
            address,
            f"POST {path} HTTP/1.1\r\nHost: localhost\r\n".encode()
            + b"Transfer-Encoding: chunked\r\n\r\n",
            *[chunk] * (limit // len(piece) + 1),
        )
    assert reply.startswith(b"HTTP/1.1 413")


def test_slow_body_times_out() -> None:
    with serve(make_app(body_timeout_s=0.1)) as address:
        reply = raw_http(
            address, b"POST /v1/recognize HTTP/1.1\r\nHost: localhost\r\nContent-Length: 9\r\n\r\n{"
        )
    assert reply.startswith(b"HTTP/1.1 408") and b'"timeout"' in reply


# --- Host, Origin ---


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({"host": "localhost:8000"}, 200),
        ({"host": "[::1]:8000"}, 200),
        ({"host": "127.0.0.1:8000", "origin": "http://127.0.0.1:8000"}, 200),
        ({"host": "api:8000"}, 200),
        ({"host": "evil.example"}, 403),
        ({"host": "127.0.0.1.evil.example"}, 403),
        ({"host": ""}, 403),
        ({"host": "127.0.0.1:8000", "origin": "https://evil.example"}, 403),
        ({"host": "127.0.0.1:8000", "origin": "http://127.0.0.1:3001"}, 403),
        ({"host": "127.0.0.1:8000", "origin": "null"}, 403),
    ],
)
def test_host_and_origin(headers: dict[str, str], status: int) -> None:
    with client_for(make_app(allowed_hosts="api")) as client:
        assert client.get("/v1/version", headers=headers).status_code == status


# --- readiness ---


def ready_app(recognizer: FakeRecognizer | None, problems: dict[str, str | None]) -> FastAPI:
    return create_app(
        Settings(),
        recognizer,
        segmenter_factory=FakeSegmenter,
        checks={"database": lambda: problems["database"]},
    )


def test_readiness_follows_database() -> None:
    problems: dict[str, str | None] = {"database": None}
    app = ready_app(FakeRecognizer(), problems)
    with client_for(app) as client:
        assert client.get("/readyz").json()["checks"] == ["bundle", "database"]
        assert metric(app, "signora_ready", check="database") == 1
        problems["database"] = "mất kết nối"
        error = error_of(client.get("/readyz"), 503)
        assert error.code is ErrorCode.NOT_READY and error.details == ["database: mất kết nối"]
        assert metric(app, "signora_ready", check="database") == 0
        assert client.get("/healthz").status_code == 200


@pytest.mark.parametrize("broken", ["missing", "warm_up", "never_runs", "role", "extractor"])
def test_bad_bundle_keeps_api_up_but_not_ready(broken: str) -> None:
    recognizer: FakeRecognizer | None = FakeRecognizer()
    assert recognizer is not None
    settings = Settings()
    if broken == "missing":
        recognizer = None
    elif broken == "warm_up":
        recognizer.error = ValueError("hỏng")
    elif broken == "never_runs":
        recognizer.reject_all = True
    elif broken == "role":
        settings = Settings(expected_role="evaluation")
    else:
        settings = Settings(expected_extractor="mediapipe-khac")
    app = create_app(settings, recognizer, segmenter_factory=FakeSegmenter)
    with client_for(app) as client:
        assert client.get("/healthz").status_code == 200
        assert error_of(client.get("/readyz"), 503).details[0].startswith("bundle: ")
        assert error_of(client.get("/v1/version"), 503).code is ErrorCode.NOT_READY
        response = client.post("/v1/recognize", json=rest_body(WORD))
        assert error_of(response, 503).code is ErrorCode.NOT_READY


def test_bundle_info_metric_has_role_and_version() -> None:
    app = make_app(FakeRecognizer(make_manifest(bundle_version="b2")))
    with client_for(app) as client:
        text = client.get("/metrics").text
    assert (
        'signora_bundle_info{bundle_version="b2",model_role="app_demo",'
        'vocabulary_version="vocab-1"} 1.0' in text
    )


@pytest.mark.parametrize("configured", [False, True])
def test_real_entrypoint_survives_missing_or_broken_bundle(
    configured: bool, tmp_path: Path
) -> None:
    app = build_app(Settings(bundle_dir=tmp_path if configured else None))
    with client_for(app) as client:
        assert client.get("/healthz").status_code == 200
        details = error_of(client.get("/readyz"), 503).details
    assert ("không nạp được bundle" in details[0]) is configured


# --- router ghép ngoài ---


class Query(BaseModel):
    text: str


def test_extra_router_errors_use_api_error() -> None:
    router = APIRouter()

    @router.post("/v1/echo")
    def echo(query: Query) -> Query:
        return query

    app = create_app(Settings(), FakeRecognizer(), routers=[router])
    with client_for(app) as client:
        assert client.post("/v1/echo", json={"text": "a"}).json() == {"text": "a"}
        bad = client.post("/v1/echo", json={"text": ["bi_mat"]})
        assert error_of(bad, 422).details == ["body.text: Input should be a valid string"]
        headers = {"content-type": "application/json"}
        garbled = client.post("/v1/echo", content=b'{"text": "\xff"}', headers=headers)
        assert error_of(garbled, 400).code is ErrorCode.INVALID_PAYLOAD
        assert error_of(client.get("/v1/echo"), 405).code is ErrorCode.PROTOCOL
        assert error_of(client.get("/khong-co"), 404).code is ErrorCode.NOT_FOUND


# --- cấu hình ---


def test_settings_from_env_and_loopback_guard() -> None:
    settings = Settings.from_env(
        {"SIGNORA_PORT": "8123", "SIGNORA_DATABASE_URL": "postgresql://u:matkhau@x/y", "PATH": "z"}
    )
    assert settings.port == 8123 and "matkhau" not in repr(settings)
    with pytest.raises(ValidationError):
        Settings.from_env({"SIGNORA_HOST": "0.0.0.0"})
    assert Settings.from_env({"SIGNORA_HOST": "0.0.0.0", "SIGNORA_IN_CONTAINER": "1"}).in_container
    with pytest.raises(ValidationError) as caught:
        Settings.from_env({"SIGNORA_PORT": "bi_mat"})
    assert "bi_mat" not in str(caught.value)


def test_json_formatter_drops_exception_text() -> None:
    try:
        json.loads("{bi_mat")
    except ValueError:
        record = logging.LogRecord("x", 40, "f", 1, "lỗi", None, sys.exc_info())
    line = JsonFormatter().format(record)
    assert json.loads(line)["error_type"] == "JSONDecodeError" and "bi_mat" not in line
