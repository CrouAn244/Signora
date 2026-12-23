import contextlib
import json
import socket
import threading
import time
from typing import Any

import pytest
from fastapi import FastAPI
from websockets.exceptions import ConnectionClosed, InvalidStatus

from services.api.app import create_app
from services.api.settings import Settings
from signora.contracts.results import ErrorCode
from signora.contracts.sequence import MAX_WS_MESSAGE_BYTES, KeypointArrays, encode_frames
from signora.contracts.stream import ErrorEvent, Incompatible, Reset
from tests.api.support import (
    FakeRecognizer,
    FakeSegmenter,
    StreamClient,
    make_app,
    make_manifest,
    metric,
    serve,
    signs,
    wait_until,
)

A, B, C = (20, 0.1, 0.9), (20, 0.4, 0.8), (20, 0.9, 0.7)


def assert_fatal(client: StreamClient, code: ErrorCode) -> None:
    message = client.receive()
    assert isinstance(message, ErrorEvent) and message.fatal and message.error.code is code
    with pytest.raises(ConnectionClosed):
        client.ws.recv(5)


def assert_idle(app: FastAPI) -> None:
    """Không còn phiên, kết nối hay frame treo sau khi client rời đi."""
    wait_until(lambda: metric(app, "signora_ws_connections") == 0)
    assert metric(app, "signora_ws_sessions") == 0
    assert metric(app, "signora_ws_backlog_frames") == 0


def test_sequence_then_new_session_on_same_connection() -> None:
    app = make_app()
    with serve(app) as address:
        with StreamClient(address) as client:
            client.start("s1")
            client.frames(signs(A, B, B), "s1")
            client.end("s1")
            segments, errors, closed = client.until_closed()
            assert errors == []
            labels = [e.result.label_vi for e in segments]
            assert labels == ["nhãn 0", "nhãn 1", "nhãn 1"]  # từ lặp có ngắt là hai đoạn
            assert [e.result.segment_id for e in segments] == [0, 1, 2]
            assert {e.result.session_id for e in segments} == {"s1"}
            assert segments[0].result.timing.wait_ms == 33
            assert (closed.reason, closed.segments, closed.frames, closed.missing_frames) == (
                ("end", 3, 75, 0)
            )
            client.start("s2")
            client.frames(signs(C), "s2")
            client.end("s2")
            assert len(client.until_closed()[0]) == 1
        assert_idle(app)
    assert metric(app, "signora_segments_total", transport="ws", status="accepted") == 4
    assert metric(app, "signora_ws_sessions_closed_total", reason="end") == 2


def test_segment_arrives_before_end() -> None:
    with serve(make_app()) as address, StreamClient(address) as client:
        client.start()
        client.frames(signs(A), chunk=5)
        assert client.receive().type == "segment"


def test_end_flushes_open_segment() -> None:
    with serve(make_app()) as address, StreamClient(address) as client:
        client.start()
        client.frames(signs(A).slice(0, 12))
        client.end()
        segments, _, closed = client.until_closed()
    assert closed.reason == "end" and [e.result.t_end_ms for e in segments] == [11 * 33]


# --- handshake ---


@pytest.mark.parametrize(
    "changes",
    [
        {"client_version": "0.9"},
        {"schema_version": "kp-v0"},
        {"extractor_version": "khac"},
        {"expected_bundle_version": "bundle-cu"},
    ],
)
def test_incompatible_hello_is_refused(changes: dict[str, str]) -> None:
    with serve(make_app()) as address, StreamClient(address, hello=False) as client:
        reply = client.hello(**changes)
        assert isinstance(reply, Incompatible) and len(reply.reasons) == 1
        assert reply.version.bundle_version == "fake-1"
        with pytest.raises(ConnectionClosed):
            client.ws.recv(5)


def test_matching_expected_bundle_is_accepted() -> None:
    with serve(make_app()) as address, StreamClient(address, hello=False) as client:
        assert client.hello(expected_bundle_version="fake-1").type == "hello_ack"


def test_first_message_must_be_hello() -> None:
    with serve(make_app()) as address, StreamClient(address, hello=False) as client:
        client.start()
        assert_fatal(client, ErrorCode.PROTOCOL)


def test_missing_hello_times_out() -> None:
    with (
        serve(make_app(ws_hello_timeout_s=0.1)) as address,
        StreamClient(address, hello=False) as client,
    ):
        assert_fatal(client, ErrorCode.TIMEOUT)


def test_not_ready_without_bundle() -> None:
    app = create_app(Settings(), None, segmenter_factory=FakeSegmenter)
    with serve(app) as address, StreamClient(address, hello=False) as client:
        assert_fatal(client, ErrorCode.NOT_READY)


@pytest.mark.parametrize(
    "options", [{"origin": "http://evil.example"}, {"additional_headers": {"Host": "evil.example"}}]
)
def test_foreign_origin_or_host_refused(options: dict[str, Any]) -> None:
    with serve(make_app()) as address, pytest.raises((InvalidStatus, ConnectionClosed)):
        StreamClient(address, **options)


# --- dữ liệu sai trong phiên ---


def broken_chunk(kind: str, arrays: KeypointArrays) -> str:
    frames = [f.model_dump() for f in encode_frames(arrays, first_seq=10)]
    if kind == "base64":
        frames[1]["points_b64"] = "?" * len(frames[1]["points_b64"])
    elif kind == "duplicate_seq":
        frames[0]["seq"] = 9
    elif kind == "stale_time":
        frames[0]["t_ms"] = 0
    elif kind == "too_many":
        frames = [{**frames[0], "seq": 100 + i, "t_ms": 10_000 + i} for i in range(61)]
    return json.dumps({"type": "frames", "session_id": "s1", "frames": frames})


@pytest.mark.parametrize(
    ("kind", "code"),
    [
        ("base64", ErrorCode.INVALID_PAYLOAD),
        ("duplicate_seq", ErrorCode.INVALID_PAYLOAD),
        ("stale_time", ErrorCode.INVALID_PAYLOAD),
        ("too_many", ErrorCode.PAYLOAD_TOO_LARGE),
    ],
)
def test_bad_chunk_closes_session_but_not_connection(kind: str, code: ErrorCode) -> None:
    words = signs(A)
    app = make_app()
    with serve(app) as address, StreamClient(address) as client:
        client.start("s1")
        client.frames(words.slice(0, 10), "s1")
        client.ws.send(broken_chunk(kind, words.slice(10, 15)))
        client.frames(words.slice(15, 25), "s1", first_seq=15)  # đến muộn: bỏ qua
        client.end("s1")
        segments, errors, closed = client.until_closed()
        assert segments == [] and closed.reason == "error" and closed.frames == 10
        assert [(e.error.code, e.session_id, e.fatal) for e in errors] == [(code, "s1", False)]
        client.start("s2")
        client.frames(words, "s2")
        client.end("s2")
        segments, errors, _ = client.until_closed()
        assert len(segments) == 1 and errors == []
    assert metric(app, "signora_errors_total", transport="ws", code=code.value) == 1


def test_missing_frames_are_reported() -> None:
    words = signs(A)
    app = make_app()
    with serve(app) as address, StreamClient(address) as client:
        client.start()
        client.frames(words.slice(0, 5))
        client.frames(words.slice(8, 25), first_seq=8)
        client.end()
        _, _, closed = client.until_closed()
    assert (closed.frames, closed.missing_frames) == (22, 3)
    assert metric(app, "signora_frames_missing_total", transport="ws") == 3


def test_oversized_message_is_fatal() -> None:
    with serve(make_app()) as address, StreamClient(address) as client:
        client.ws.send(" " * (MAX_WS_MESSAGE_BYTES + 1))
        assert_fatal(client, ErrorCode.PAYLOAD_TOO_LARGE)


def test_binary_message_is_fatal() -> None:
    with serve(make_app()) as address, StreamClient(address) as client:
        client.ws.send(b"{}")
        assert_fatal(client, ErrorCode.PROTOCOL)


def test_unknown_session_and_reused_id() -> None:
    with serve(make_app()) as address, StreamClient(address) as client:
        client.end("la")
        message = client.receive()
        assert isinstance(message, ErrorEvent) and message.error.code is ErrorCode.PROTOCOL
        client.start("s1")
        client.cancel("s1")
        assert client.until_closed()[2].reason == "cancel"
        client.start("s1")
        message = client.receive()
        assert isinstance(message, ErrorEvent) and message.session_id == "s1" and not message.fatal


def test_second_start_refused_while_first_keeps_running() -> None:
    with serve(make_app()) as address, StreamClient(address) as client:
        client.start("s1")
        client.start("s2")
        _, errors, closed = client.until_closed()
        assert closed.session_id == "s2" and errors[0].session_id == "s2"
        client.frames(signs(A), "s1")
        client.end("s1")
        segments, errors, closed = client.until_closed()
        assert closed.session_id == "s1" and len(segments) == 1 and errors == []


def test_repeated_soft_errors_become_fatal() -> None:
    with serve(make_app()) as address, StreamClient(address) as client:
        for _ in range(21):
            client.ws.send("{}")
        messages = [client.receive() for _ in range(21)]
        assert [m.fatal for m in messages if isinstance(m, ErrorEvent)] == [False] * 20 + [True]


# --- cancel, reset, mất kết nối ---


def test_cancel_drops_running_inference() -> None:
    recognizer = FakeRecognizer()
    app = make_app(recognizer)
    with serve(app) as address, StreamClient(address) as client:
        recognizer.delay_s = 0.4
        before = len(recognizer.seen)
        client.start("s1")
        client.frames(signs(A, B), "s1")
        wait_until(lambda: len(recognizer.seen) > before)
        started = time.monotonic()
        client.cancel("s1")
        segments, errors, closed = client.until_closed()
        assert time.monotonic() - started < 0.3, "cancel phải trả lời ngay"
        assert (segments, errors, closed.reason, closed.segments) == ([], [], "cancel", 0)
        recognizer.delay_s = 0
        client.start("s2")
        client.frames(signs(C), "s2")
        client.end("s2")
        segments, _, _ = client.until_closed()
        assert [(e.result.session_id, e.result.label_vi) for e in segments] == [("s2", "nhãn 2")]
        with pytest.raises(TimeoutError):  # đợi quá lúc suy luận cũ xong: không có đoạn muộn
            client.ws.recv(0.5)
    assert len(recognizer.seen) == before + 2  # từ thứ hai của s1 không hề được suy luận


def test_cancel_after_end_stops_pending_segments() -> None:
    recognizer = FakeRecognizer()
    with serve(make_app(recognizer)) as address, StreamClient(address) as client:
        recognizer.delay_s = 0.3
        client.start()
        client.frames(signs(A, B, C))
        client.end()
        client.cancel()
        segments, _, closed = client.until_closed()
    assert closed.reason == "cancel" and closed.segments == len(segments) == 0


def test_reset_drops_open_segment_and_keeps_counting() -> None:
    words = signs(A, B, C)
    with serve(make_app()) as address, StreamClient(address) as client:
        client.start()
        client.frames(words.slice(0, 35))  # A trọn vẹn, B mới được 10 frame
        client.send(Reset(session_id="s1"))
        client.frames(words.slice(45, 75), first_seq=45)
        client.end()
        segments, errors, closed = client.until_closed()
    assert errors == []
    assert [(e.result.segment_id, e.result.label_vi) for e in segments] == [
        (0, "nhãn 0"),
        (1, "nhãn 2"),
    ]
    assert closed.frames == 65 and closed.missing_frames == 10


def test_disconnect_frees_session_and_reconnect_starts_clean() -> None:
    recognizer = FakeRecognizer()
    app = make_app(recognizer, ws_max_sessions=1, ws_max_connections=1)
    with serve(app) as address:
        recognizer.delay_s = 0.2
        with StreamClient(address) as client:
            client.start()
            client.frames(signs(A, B).slice(0, 40))
        assert_idle(app)
        recognizer.delay_s = 0
        with StreamClient(address) as client:
            client.start()
            client.frames(signs(C))
            client.end()
            segments, _, _ = client.until_closed()
        assert [(e.result.segment_id, e.result.label_vi) for e in segments] == [(0, "nhãn 2")]


def test_bundle_change_needs_new_handshake() -> None:
    """Đổi bundle là khởi động lại API: phiên cũ mất, client pin bundle cũ bị từ chối rõ."""
    with serve(make_app()) as address, StreamClient(address) as client:
        client.start()
    swapped = make_app(FakeRecognizer(make_manifest(bundle_version="fake-2")))
    with serve(swapped) as address, StreamClient(address, hello=False) as client:
        reply = client.hello(expected_bundle_version="fake-1")
        assert isinstance(reply, Incompatible) and "fake-2" in reply.reasons[0]


# --- giới hạn, backpressure, hết giờ ---


def test_backpressure_lets_fast_sender_finish() -> None:
    """Gửi 900 frame một mạch vào backlog 60 frame: chậm lại chứ không mất hay lỗi."""
    recognizer = FakeRecognizer()
    app = make_app(recognizer, ws_backlog_frames=60)
    with serve(app) as address, StreamClient(address) as client:
        recognizer.delay_s = 0.01
        client.start()
        client.frames(signs(*[A, B, C] * 12), chunk=60)
        client.end()
        segments, errors, closed = client.until_closed()
        assert errors == [] and len(segments) == 36 and closed.frames == 900


def test_stuck_backlog_reports_overflow() -> None:
    recognizer = FakeRecognizer()
    app = make_app(recognizer, ws_backlog_frames=60, ws_backlog_wait_s=0.1)
    with serve(app) as address, StreamClient(address) as client:
        recognizer.delay_s = 1
        client.start("s1")
        client.frames(signs(A, B, C, A, B, C), "s1")
        segments, errors, closed = client.until_closed()
        assert segments == [] and closed.reason == "error"
        assert [e.error.code for e in errors] == [ErrorCode.BUFFER_OVERFLOW]
        assert metric(app, "signora_ws_backlog_frames") == 0
        recognizer.delay_s = 0
        client.start("s2")
        client.frames(signs(A), "s2")
        client.end("s2")
        assert client.until_closed()[2].reason == "end"


def test_session_and_connection_limits() -> None:
    app = make_app(ws_max_sessions=1, ws_max_connections=2)
    with serve(app) as address, StreamClient(address) as first, StreamClient(address) as second:
        first.start("a")
        wait_until(lambda: metric(app, "signora_ws_sessions") == 1)
        second.start("b")
        _, errors, closed = second.until_closed()
        assert errors[0].error.code is ErrorCode.SESSION_LIMIT and closed.session_id == "b"
        with StreamClient(address, hello=False) as third:
            assert_fatal(third, ErrorCode.SESSION_LIMIT)
        first.cancel("a")
        first.until_closed()
        second.start("c")
        second.end("c")
        assert second.until_closed()[2].reason == "end"


def test_idle_session_then_idle_connection_time_out() -> None:
    app = make_app(ws_session_idle_s=0.1, ws_connection_idle_s=0.3)
    with serve(app) as address, StreamClient(address) as client:
        client.start()
        _, errors, closed = client.until_closed()
        assert errors[0].error.code is ErrorCode.TIMEOUT and closed.reason == "error"
        assert_fatal(client, ErrorCode.TIMEOUT)


def test_idle_timer_does_not_fire_while_draining_after_end() -> None:
    recognizer = FakeRecognizer()
    app = make_app(recognizer, ws_session_idle_s=0.1, ws_connection_idle_s=0.1)
    with serve(app) as address, StreamClient(address) as client:
        recognizer.delay_s = 0.4
        client.start()
        client.frames(signs(A))
        client.end()
        segments, errors, closed = client.until_closed()
    assert len(segments) == 1 and errors == [] and closed.reason == "end"


def test_session_frame_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("services.api.stream.MAX_SESSION_FRAMES", 40)
    with serve(make_app()) as address, StreamClient(address) as client:
        client.start()
        client.frames(signs(A, B), chunk=25)
        _, errors, closed = client.until_closed()
    assert errors[0].error.code is ErrorCode.SESSION_LIMIT and closed.frames == 25


@pytest.mark.parametrize("slow", [False, True])
def test_recognizer_failure_closes_session_only(slow: bool) -> None:
    recognizer = FakeRecognizer()
    app = make_app(recognizer, infer_timeout_s=0.1 if slow else 20)
    with serve(app) as address, StreamClient(address) as client:
        if slow:
            recognizer.delay_s = 0.3
        else:
            recognizer.error = RuntimeError("bi_mat")
        client.start("s1")
        client.frames(signs(A), "s1")
        _, errors, closed = client.until_closed()
        expected = ErrorCode.TIMEOUT if slow else ErrorCode.INTERNAL
        assert errors[0].error.code is expected and closed.reason == "error"
        assert "bi_mat" not in errors[0].model_dump_json()
        recognizer.error, recognizer.delay_s = None, 0
        client.start("s2")
        client.cancel("s2")
        assert client.until_closed()[2].reason == "cancel"


def test_client_that_never_reads_is_dropped() -> None:
    # Đệm nhỏ ở cả hai đầu: Linux tự nới đệm TCP tới hàng chục MB nên server mãi không nghẽn.
    app = make_app(ws_send_timeout_s=0.2)
    with serve(app, send_buffer=8192) as address:
        host, port = address.split(":")
        raw = socket.socket()
        raw.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8192)
        raw.connect((host, int(port)))
        client = StreamClient(address, max_queue=1, sock=raw)

        def flood() -> None:
            with contextlib.suppress(ConnectionClosed, OSError):
                for i in range(200_000):
                    client.start(f"s-{i}")
                    client.cancel(f"s-{i}")

        sender = threading.Thread(target=flood, daemon=True)
        sender.start()
        try:
            assert_idle(app)  # client vẫn mở kết nối: chính server phải bỏ nó
        finally:
            with contextlib.suppress(OSError):
                raw.shutdown(socket.SHUT_RDWR)
            sender.join(10)
            raw.close()
    assert metric(app, "signora_ws_sessions_closed_total", reason="cancel") > 100
    assert metric(app, "signora_errors_total", transport="ws", code="protocol") == 0
