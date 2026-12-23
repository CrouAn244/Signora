"""Client REST và WebSocket chạy với API giả thật sự lắng nghe trên loopback."""

import socket
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import CancelledError
from dataclasses import replace

import pytest

from apps.desktop.config import Settings
from apps.desktop.net import ApiClient, ClientError, Network, check_compatible
from apps.desktop.stream import MAX_PENDING_FRAMES, Failed, Opened, StreamEvent, StreamSession
from signora.contracts.results import ApiError, ErrorCode, SegmentResult, SegmentStatus
from signora.contracts.sequence import MAX_CHUNK_FRAMES, KeypointSequence
from signora.contracts.stream import Cancel, Closed, Frames, Hello, Reset, Start
from tests.desktop.fake_api import EXTRACTOR, FakeApi, segment
from tests.desktop.helpers import frames, wait_for

ACCEPTED = SegmentStatus.ACCEPTED


@pytest.fixture
def network() -> Iterator[Network]:
    value = Network()
    yield value
    assert value.close()


def settings(api: FakeApi) -> Settings:
    return Settings(api_url=api.url, connect_timeout_s=2, request_timeout_s=2)


def sequence(count: int = 12) -> KeypointSequence:
    return KeypointSequence(
        extractor_version=EXTRACTOR, fps_nominal=30, width=640, height=480, frames=frames(count)
    )


def error_of(call: Callable[[], object]) -> ClientError:
    with pytest.raises(ClientError) as caught:
        call()
    return caught.value


def test_version_and_compatibility(api: FakeApi, network: Network) -> None:
    client = ApiClient(settings(api))
    info = network.submit(client.version()).result(5)
    assert info == api.script.version
    assert check_compatible(info, "kp-v1", EXTRACTOR) == []
    assert len(check_compatible(info, "kp-v2", "khac")) == 2


def test_recognize_sends_exact_sequence(api: FakeApi, network: Network) -> None:
    client = ApiClient(settings(api))
    sent = sequence()
    result = network.submit(client.recognize(sent, "demo-1")).result(5)
    assert result.label_vi == "cảm ơn"
    assert api.script.sequences == [sent]


def test_result_from_other_bundle_is_rejected(api: FakeApi, network: Network) -> None:
    api.script.recognize = lambda _: segment(["đi"], bundle_version="demo-2")
    client = ApiClient(settings(api))
    error = error_of(lambda: network.submit(client.recognize(sequence(), "demo-1")).result(5))
    assert error.code is ErrorCode.INCOMPATIBLE


def test_api_error_and_unreachable(api: FakeApi, network: Network) -> None:
    api.script.error = (503, ApiError(code=ErrorCode.NOT_READY, message="đang nạp"))
    client = ApiClient(settings(api))
    error = error_of(lambda: network.submit(client.recognize(sequence(), "demo-1")).result(5))
    assert error.code is ErrorCode.NOT_READY and "đang nạp" in error.detail
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{unused.getsockname()[1]}"
        gone = ApiClient(Settings(api_url=url, connect_timeout_s=1))
        error = error_of(lambda: network.submit(gone.version()).result(9))
        assert "Không kết nối được API" in error.message


def test_timeout_then_retry(api: FakeApi, network: Network) -> None:
    client = ApiClient(replace(settings(api), request_timeout_s=0.3))
    api.script.delay_s = 1
    error = error_of(lambda: network.submit(client.recognize(sequence(), "demo-1")).result(5))
    assert "không phản hồi kịp" in error.message
    api.script.delay_s = 0
    assert network.submit(client.recognize(sequence(), "demo-1")).result(5)


def test_cancel_returns_at_once(api: FakeApi, network: Network) -> None:
    api.script.delay_s = 1.5
    client = ApiClient(settings(api))
    future = network.submit(client.recognize(sequence(), "demo-1"))
    wait_for(lambda: api.script.sequences)
    started = time.monotonic()
    future.cancel()
    with pytest.raises(CancelledError):
        future.result(1)
    assert time.monotonic() - started < 0.5


def test_media_only_from_api_origin(api: FakeApi, network: Network) -> None:
    api.script.media["clip một"] = ("video/mp4", b"abc")
    client = ApiClient(settings(api))
    assert network.submit(client.media("/v1/media/clip một")).result(5) == b"abc"
    for url in ("http://example.com/a.mp4", "//example.com/a.mp4", "file:///c:/a.mp4"):
        assert "bị chặn" in error_of(network.submit(client.media(url)).result).message
    missing = error_of(lambda: network.submit(client.media("/v1/media/khac")).result(5))
    assert missing.code is ErrorCode.NOT_FOUND


class Events:
    def __init__(self) -> None:
        self.items: list[StreamEvent] = []
        self.gate = threading.Event()

    def __call__(self, event: StreamEvent) -> None:
        self.items.append(event)

    def of[T](self, kind: type[T]) -> list[T]:
        return [item for item in self.items if isinstance(item, kind)]


def open_stream(
    api: FakeApi, network: Network, events: Events, session_id: str = "s1", **changes: str
) -> StreamSession:
    hello = Hello.model_validate(
        {
            "client_version": "1.0",
            "schema_version": "kp-v1",
            "extractor_version": EXTRACTOR,
            "expected_bundle_version": "demo-1",
        }
        | changes
    )
    start = Start(session_id=session_id, fps_nominal=30, width=640, height=480)
    config = replace(settings(api), stream_close_timeout_s=0.5)
    return StreamSession(network, config, hello, start, events)


def test_stream_sends_all_frames_in_order_and_flushes(api: FakeApi, network: Network) -> None:
    api.script.stream_words = [(["đi"], ACCEPTED), (["đi"], ACCEPTED)]
    events = Events()
    session = open_stream(api, network, events)
    sent = frames(150)
    for frame in sent:
        assert session.push(frame)
    session.end()
    wait_for(lambda: events.of(Closed))
    chunks = [m for m in api.script.messages if isinstance(m, Frames)]
    assert [f for chunk in chunks for f in chunk.frames] == sent
    assert max(len(chunk.frames) for chunk in chunks) <= MAX_CHUNK_FRAMES
    assert [r.segment_id for r in events.of(SegmentResult)] == [0, 1]
    assert isinstance(events.items[0], Opened)
    assert not session.push(sent[0])


def test_segment_arrives_before_end(api: FakeApi, network: Network) -> None:
    api.script.stream_words = [(["đi"], ACCEPTED)]
    events = Events()
    session = open_stream(api, network, events)
    for frame in frames(5):
        session.push(frame)
    wait_for(lambda: events.of(SegmentResult))
    assert not events.of(Closed)
    session.end()
    session.wait(5)


def test_cancel_silences_and_still_tells_server(api: FakeApi, network: Network) -> None:
    api.script.stream_words = [(["đi"], ACCEPTED)] * 3
    events = Events()
    session = open_stream(api, network, events)
    wait_for(lambda: events.of(Opened))
    session.cancel()
    count = len(events.items)
    session.wait(5)
    assert len(events.items) == count
    assert isinstance(api.script.messages[-1], Cancel)


def test_reset_keeps_session(api: FakeApi, network: Network) -> None:
    events = Events()
    session = open_stream(api, network, events)
    session.push(frames(1)[0])
    session.reset()
    session.push(frames(2)[1])
    session.end()
    wait_for(lambda: events.of(Closed))
    kinds = [type(m) for m in api.script.messages[2:5]]
    assert kinds == [Frames, Reset, Frames]


def test_lost_connection_reports_and_new_session_works(api: FakeApi, network: Network) -> None:
    api.script.stream_words = [(["đi"], ACCEPTED)]
    api.script.drop_after_segments = 1
    events = Events()
    session = open_stream(api, network, events)
    for frame in frames(5):
        session.push(frame)
    wait_for(lambda: events.of(Failed))
    assert "Mất kết nối" in events.of(Failed)[0].error.message
    assert len(events.of(SegmentResult)) == 1
    api.script.drop_after_segments = None
    second = Events()
    again = open_stream(api, network, second, "s2")
    again.end()
    wait_for(lambda: second.of(Closed))


@pytest.mark.parametrize(
    "change", [{"extractor_version": "khac"}, {"expected_bundle_version": "demo-0"}]
)
def test_incompatible_stream_is_refused(
    api: FakeApi, network: Network, change: dict[str, str]
) -> None:
    events = Events()
    session = open_stream(api, network, events, **change)
    wait_for(lambda: events.of(Failed))
    assert events.of(Failed)[0].error.code is ErrorCode.INCOMPATIBLE
    assert not events.of(Opened)
    session.wait(5)


def test_fatal_server_error_reason_is_reported(api: FakeApi, network: Network) -> None:
    api.script.fatal = ErrorCode.BUFFER_OVERFLOW
    events = Events()
    session = open_stream(api, network, events)
    for frame in frames(200):
        session.push(frame)
    wait_for(lambda: events.of(Failed))
    assert events.of(Failed)[0].error.code is ErrorCode.BUFFER_OVERFLOW


def test_session_error_is_a_failure_not_a_normal_end(api: FakeApi, network: Network) -> None:
    api.script.session_error = ErrorCode.TIMEOUT
    events = Events()
    session = open_stream(api, network, events)
    session.push(frames(1)[0])
    wait_for(lambda: events.of(Failed))
    assert events.of(Failed)[0].error.code is ErrorCode.TIMEOUT
    assert not events.of(Closed)


def test_end_without_closed_times_out(api: FakeApi, network: Network) -> None:
    api.script.ignore_end = True
    events = Events()
    open_stream(api, network, events).end()
    wait_for(lambda: events.of(Failed))
    assert events.of(Failed)[0].error.code is ErrorCode.TIMEOUT


def test_full_queue_drops_new_frames(network: Network) -> None:
    with socket.socket() as silent:  # nhận kết nối TCP nhưng không bao giờ trả lời
        silent.bind(("127.0.0.1", 0))
        silent.listen()
        config = Settings(api_url=f"http://127.0.0.1:{silent.getsockname()[1]}")
        hello = Hello(client_version="1.0", schema_version="kp-v1", extractor_version=EXTRACTOR)
        start = Start(session_id="s1", fps_nominal=30, width=640, height=480)
        session = StreamSession(network, config, hello, start, Events())
        results = [session.push(frame) for frame in frames(MAX_PENDING_FRAMES + 20)]
        assert results == [True] * MAX_PENDING_FRAMES + [False] * 20
        assert session.dropped == 20


def test_close_cancels_running_work() -> None:
    network = Network()
    with FakeApi() as server:
        server.script.delay_s = 1
        network.submit(ApiClient(settings(server)).recognize(sequence(), "demo-1"))
        started = time.monotonic()
        assert network.close()
        assert time.monotonic() - started < 0.8
