"""Kiểm API đang chạy bằng chuỗi tổng hợp: đúng phiên bản, sẵn sàng, suy luận REST và WS.

python -m services.api.smoke --bundle-version V --role R --extractor E [--url http://127.0.0.1:8000]
"""

import argparse
import sys

import httpx
from websockets.sync.client import connect

from services.api.engine import warmup_sequence
from signora.contracts.results import CLIENT_VERSION, SegmentResult, SegmentStatus, VersionInfo
from signora.contracts.sequence import KeypointSequence, encode_frames
from signora.contracts.stream import (
    SERVER_MESSAGE,
    Closed,
    End,
    ErrorEvent,
    Frames,
    Hello,
    HelloAck,
    SegmentEvent,
    Start,
)


class SmokeFailure(Exception):
    pass


def check_api(url: str, bundle_version: str, role: str, extractor: str) -> str:
    sequence = warmup_sequence()
    frames = encode_frames(sequence)
    expected = (bundle_version, role, extractor)
    with httpx.Client(base_url=url, trust_env=False, timeout=30) as client:
        ready = client.get("/readyz")
        if ready.status_code != 200:
            raise SmokeFailure(f"/readyz trả {ready.status_code}: {ready.text[:300]}")
        info = VersionInfo.model_validate_json(client.get("/v1/version").content)
        actual = (info.bundle_version, info.model_role, info.extractor_version)
        if actual != expected:
            raise SmokeFailure(f"API chạy {actual}, cần {expected}")
        body = KeypointSequence(
            extractor_version=extractor,
            fps_nominal=30,
            width=sequence.width,
            height=sequence.height,
            frames=frames,
        )
        reply = client.post("/v1/recognize", content=body.model_dump_json())
        if reply.status_code != 200:
            raise SmokeFailure(f"/v1/recognize trả {reply.status_code}: {reply.text[:300]}")
        result = SegmentResult.model_validate_json(reply.content)
        if (result.bundle_version, result.model_role) != expected[:2]:
            raise SmokeFailure("kết quả nhận diện đến từ bundle khác")
        if result.status is SegmentStatus.INVALID_INPUT:
            raise SmokeFailure("mô hình không chạy: chuỗi thử bị coi là không hợp lệ")

    with connect(url.replace("http", "ws", 1) + "/v1/stream", proxy=None) as ws:
        hello = Hello(
            client_version=CLIENT_VERSION,
            schema_version="kp-v1",
            extractor_version=extractor,
            expected_bundle_version=bundle_version,
        )
        ws.send(hello.model_dump_json())
        if not isinstance(SERVER_MESSAGE.validate_json(ws.recv(10)), HelloAck):
            raise SmokeFailure("WebSocket từ chối handshake")
        start = Start(
            session_id="smoke", fps_nominal=30, width=sequence.width, height=sequence.height
        )
        for message in (
            start,
            Frames(session_id="smoke", frames=frames),
            End(session_id="smoke"),
        ):
            ws.send(message.model_dump_json())
        segments = 0
        while not isinstance(event := SERVER_MESSAGE.validate_json(ws.recv(30)), Closed):
            if isinstance(event, ErrorEvent):
                raise SmokeFailure(f"WebSocket báo lỗi {event.error.code}")
            segments += isinstance(event, SegmentEvent)
        if event.reason != "end" or event.frames != len(frames):
            raise SmokeFailure(f"phiên WebSocket đóng bất thường: {event.reason}")
        if segments != 1 or event.segments != 1:
            raise SmokeFailure(f"phiên WebSocket ra {segments} đoạn, cần 1")
    return f"bundle {bundle_version} ({role}), REST {result.status}, WS {segments} đoạn"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--bundle-version", required=True)
    parser.add_argument("--role", required=True)
    parser.add_argument("--extractor", required=True)
    args = parser.parse_args(argv)
    try:
        print("PASS", check_api(args.url, args.bundle_version, args.role, args.extractor))
    except (SmokeFailure, httpx.HTTPError, OSError, ValueError) as error:
        print(f"FAIL {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
