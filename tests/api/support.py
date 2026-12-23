"""Bản giả và server thật (uvicorn trên cổng loopback ngẫu nhiên) cho test API."""

import json
import socket
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI
from websockets.sync.client import ClientConnection, connect

from services.api.app import create_app
from services.api.settings import Settings
from signora.contracts.bundle import BundleManifest, Label, SegmentationConfig, Threshold
from signora.contracts.codec import LEFT_HAND_SLICE, NUM_POINTS
from signora.contracts.interfaces import Prediction, Recognizer, Segment
from signora.contracts.results import CLIENT_VERSION, Candidate, DataTier, SegmentStatus
from signora.contracts.sequence import KeypointArrays, encode_frames
from signora.contracts.stream import (
    SERVER_MESSAGE,
    Cancel,
    ClientMessage,
    Closed,
    End,
    ErrorEvent,
    Frames,
    Hello,
    HelloAck,
    SegmentEvent,
    ServerMessage,
    Start,
)

EXTRACTOR = "mediapipe-1.2.3-holistic-video-1"
STEP_MS = 33
TIERS: tuple[DataTier, ...] = ("core_si447", "core_si447", "supplemental_low_data")


def make_manifest(**changes: Any) -> BundleManifest:
    values: dict[str, Any] = {
        "bundle_version": "fake-1",
        "model_role": "app_demo",
        "vocabulary": "app-demo",
        "vocabulary_version": "vocab-1",
        "model_kind": "svm",
        "model_config_json": {},
        "extractor_version": EXTRACTOR,
        "extractor_asset_sha256": "a" * 64,
        "training_manifest_hash": "synthetic",
        "labels": [
            Label(label_id=i, source_label=f"nhãn_{i}", label_vi=f"nhãn {i}", data_tier=tier)
            for i, tier in enumerate(TIERS)
        ],
        "threshold": Threshold(
            accept_score=0.5, score_rule="max_softmax", source="heuristic", note="giả"
        ),
        "segmentation": SegmentationConfig(),
        "seed": 0,
        "code_sha": "test",
        "files": {},
    }
    return BundleManifest(**{**values, **changes})


class FakeRecognizer:
    """Nhãn quyết định bởi x của điểm 0: [0, .3) nhãn 0, [.3, .6) nhãn 1, còn lại nhãn 2.

    y của điểm 0 là score. Ghi lại mọi chuỗi đã nhận để so tensor sau giải mã.
    """

    def __init__(self, manifest: BundleManifest | None = None, delay_s: float = 0) -> None:
        self._manifest = manifest or make_manifest()
        self.delay_s = delay_s
        self.seen: list[KeypointArrays] = []
        self.error: Exception | None = None
        self.reject_all = False

    @property
    def manifest(self) -> BundleManifest:
        return self._manifest

    def predict(self, sequence: KeypointArrays, top_k: int = 3) -> Prediction:
        self.seen.append(sequence)
        time.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        if len(sequence) < 3 or self.reject_all:
            return Prediction(SegmentStatus.INVALID_INPUT, (), "quá ngắn")
        x, y = (float(v) for v in sequence.points[:, 0, :2].mean(axis=0))
        order = sorted(range(3), key=lambda i: i != min(int(x / 0.3), 2))
        candidates = tuple(
            Candidate(
                label_id=i,
                label_vi=self._manifest.labels[i].label_vi,
                score=y / (rank + 1),
                data_tier=self._manifest.labels[i].data_tier,
            )
            for rank, i in enumerate(order)
        )[:top_k]
        status = SegmentStatus.ACCEPTED if y >= 0.5 else SegmentStatus.UNCERTAIN
        return Prediction(status, candidates, None, normalize_ms=1.0, infer_ms=2.0)


class FakeSegmenter:
    """Một đoạn là các frame liên tiếp có tay trái; chốt khi mất tay hoặc nhảy t_ms > max_gap_ms.

    Xử lý từng frame nên kết quả không phụ thuộc cách chia chunk.
    """

    def __init__(self, config: SegmentationConfig, width: int, height: int) -> None:
        self.config = config
        self.size = (width, height)
        self._open: list[tuple[Any, Any, int]] = []
        self._next_id = 0

    def push(self, chunk: KeypointArrays) -> list[Segment]:
        out: list[Segment] = []
        for points, mask, t in zip(chunk.points, chunk.mask, chunk.t_ms, strict=True):
            t_ms = int(t)
            if self._open and t_ms - self._open[-1][2] > self.config.max_gap_ms:
                out += self._close(t_ms)
            if mask[LEFT_HAND_SLICE].any():
                self._open.append((points, mask, t_ms))
            else:
                out += self._close(t_ms)
        return out

    def _close(self, t_ms: int) -> list[Segment]:
        frames, self._open = self._open, []
        if not frames:
            return []
        points, mask, times = zip(*frames, strict=True)
        sequence = KeypointArrays(
            np.stack(points), np.stack(mask), np.array(times, dtype=np.int64), *self.size
        )
        self._next_id += 1
        return [Segment(self._next_id - 1, sequence, t_ms)]

    def flush(self) -> list[Segment]:
        return self._close(self._open[-1][2]) if self._open else []

    def reset(self) -> None:
        self._open = []


def signs(*parts: tuple[int, float, float]) -> KeypointArrays:
    """Mỗi part (số frame, x, y) là một từ, sau mỗi từ có 5 frame nghỉ (không thấy tay)."""
    rng = np.random.default_rng(0)
    points, masks = [], []
    for count, x, y in parts:
        block = rng.random((count + 5, NUM_POINTS, 3)).astype(np.float32)
        block[:, 0, 0], block[:, 0, 1] = x, y
        mask = np.ones((count + 5, NUM_POINTS), dtype=np.bool_)
        mask[count:, LEFT_HAND_SLICE] = False
        mask[::4, 3] = False
        block[~mask] = 0
        points.append(block)
        masks.append(mask)
    all_points = np.concatenate(points)
    t_ms = np.arange(len(all_points), dtype=np.int64) * STEP_MS
    return KeypointArrays(all_points, np.concatenate(masks), t_ms, 640, 480)


def rest_body(arrays: KeypointArrays, **changes: object) -> dict[str, Any]:
    body = {
        "extractor_version": EXTRACTOR,
        "fps_nominal": 30,
        "width": arrays.width,
        "height": arrays.height,
        "frames": [f.model_dump() for f in encode_frames(arrays)],
    }
    return {**body, **changes}


def make_app(recognizer: Recognizer | None = None, **settings: Any) -> FastAPI:
    return create_app(
        Settings(**settings), recognizer or FakeRecognizer(), segmenter_factory=FakeSegmenter
    )


@contextmanager
def serve(app: FastAPI, *, send_buffer: int | None = None) -> Iterator[str]:
    """Trả 'host:port' của uvicorn thật chạy trong luồng riêng."""
    listener = socket.socket()
    if send_buffer is not None:  # kết nối nhận từ socket này thừa hưởng cỡ đệm
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, send_buffer)
    listener.bind(("127.0.0.1", 0))
    address = f"127.0.0.1:{listener.getsockname()[1]}"
    config = uvicorn.Config(app, log_config=None, access_log=False, ws_max_size=256_000)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, args=([listener],), daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert thread.is_alive() and time.monotonic() < deadline, "server không khởi động"
        time.sleep(0.005)
    try:
        yield address
    finally:
        server.should_exit = True
        thread.join(10)
        assert not thread.is_alive(), "server không dừng"


class StreamClient:
    def __init__(self, address: str, *, hello: bool = True, **options: Any) -> None:
        self.ws: ClientConnection = connect(
            f"ws://{address}/v1/stream", proxy=None, compression=None, legacy=True, **options
        )
        if hello:
            assert isinstance(self.hello(), HelloAck)

    def __enter__(self) -> "StreamClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.ws.close()

    def send(self, message: ClientMessage) -> None:
        self.ws.send(message.model_dump_json())

    def receive(self, timeout: float = 5) -> ServerMessage:
        return SERVER_MESSAGE.validate_json(self.ws.recv(timeout))

    def hello(self, **changes: Any) -> ServerMessage:
        values = {
            "client_version": CLIENT_VERSION,
            "schema_version": "kp-v1",
            "extractor_version": EXTRACTOR,
        }
        self.send(Hello(**{**values, **changes}))
        return self.receive()

    def start(self, session_id: str = "s1", width: int = 640, height: int = 480) -> None:
        self.send(Start(session_id=session_id, fps_nominal=30, width=width, height=height))

    def frames(
        self, arrays: KeypointArrays, session_id: str = "s1", chunk: int = 30, first_seq: int = 0
    ) -> None:
        for i in range(0, len(arrays), chunk):
            part = arrays.slice(i, min(i + chunk, len(arrays)))
            self.send(Frames(session_id=session_id, frames=encode_frames(part, first_seq + i)))

    def end(self, session_id: str = "s1") -> None:
        self.send(End(session_id=session_id))

    def cancel(self, session_id: str = "s1") -> None:
        self.send(Cancel(session_id=session_id))

    def until_closed(
        self, timeout: float = 5
    ) -> tuple[list[SegmentEvent], list[ErrorEvent], Closed]:
        segments: list[SegmentEvent] = []
        errors: list[ErrorEvent] = []
        while True:
            message = self.receive(timeout)
            if isinstance(message, Closed):
                return segments, errors, message
            if isinstance(message, SegmentEvent):
                segments.append(message)
            elif isinstance(message, ErrorEvent):
                errors.append(message)
            else:
                raise AssertionError(message)


def metric(app: FastAPI, name: str, **labels: str) -> float:
    return app.state.metrics.registry.get_sample_value(name, labels) or 0.0


def wait_until(condition: Callable[[], bool], timeout: float = 5) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "hết giờ chờ"
        time.sleep(0.01)


def parse_logs(text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in text.splitlines() if line.startswith("{")]
