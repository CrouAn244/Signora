"""Phát lại cùng một chuỗi qua ba đường: offline (oracle), REST từng đoạn, WS theo chunk.

Nhận Recognizer và SegmenterFactory bất kỳ nên chạy được với bản giả lẫn bundle/segmenter thật.
"""

from dataclasses import dataclass

import httpx

from services.api.engine import SegmenterFactory
from signora.contracts.interfaces import Prediction, Recognizer, Segment
from signora.contracts.results import SegmentResult
from signora.contracts.sequence import KeypointArrays, KeypointSequence, encode_frames
from tests.api.support import StreamClient


@dataclass(frozen=True, slots=True)
class Outcome:
    """Phần phải giống hệt nhau giữa các đường; score so riêng vì có dung sai."""

    t_start_ms: int
    t_end_ms: int
    status: str
    label_id: int | None
    top_labels: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Replay:
    outcomes: list[Outcome]
    scores: list[float]


def _from_result(result: SegmentResult) -> tuple[Outcome, list[float]]:
    return (
        Outcome(
            result.t_start_ms,
            result.t_end_ms,
            result.status.value,
            result.label_id,
            tuple(c.label_id for c in result.top_k),
        ),
        [c.score for c in result.top_k],
    )


def _collect(results: list[SegmentResult]) -> Replay:
    pairs = [_from_result(result) for result in results]
    return Replay([p[0] for p in pairs], [score for p in pairs for score in p[1]])


def offline_segments(
    factory: SegmenterFactory, recognizer: Recognizer, arrays: KeypointArrays
) -> list[Segment]:
    segmenter = factory(recognizer.manifest.segmentation, arrays.width, arrays.height)
    return segmenter.push(arrays) + segmenter.flush()


def offline_replay(recognizer: Recognizer, segments: list[Segment], top_k: int = 3) -> Replay:
    outcomes, scores = [], []
    for segment in segments:
        prediction: Prediction = recognizer.predict(segment.sequence, top_k)
        labels = tuple(c.label_id for c in prediction.top_k)
        outcomes.append(
            Outcome(
                int(segment.sequence.t_ms[0]),
                int(segment.sequence.t_ms[-1]),
                prediction.status.value,
                labels[0] if prediction.status.value == "accepted" else None,
                labels,
            )
        )
        scores += [c.score for c in prediction.top_k]
    return Replay(outcomes, scores)


def rest_replay(address: str, extractor_version: str, segments: list[Segment]) -> Replay:
    results = []
    with httpx.Client(base_url=f"http://{address}", trust_env=False, timeout=30) as client:
        for segment in segments:
            sequence = segment.sequence
            body = KeypointSequence(
                extractor_version=extractor_version,
                fps_nominal=30,
                width=sequence.width,
                height=sequence.height,
                frames=encode_frames(sequence),
            )
            response = client.post(
                "/v1/recognize",
                content=body.model_dump_json(),
                headers={"content-type": "application/json"},
            )
            assert response.status_code == 200, response.text
            results.append(SegmentResult.model_validate_json(response.content))
    return _collect(results)


def ws_replay(address: str, extractor_version: str, arrays: KeypointArrays, chunk: int) -> Replay:
    with StreamClient(address, hello=False) as client:
        assert client.hello(extractor_version=extractor_version).type == "hello_ack"
        client.start("parity", arrays.width, arrays.height)
        client.frames(arrays, "parity", chunk)
        client.end("parity")
        segments, errors, closed = client.until_closed(30)
    assert errors == [] and closed.reason == "end" and closed.frames == len(arrays)
    assert [e.result.segment_id for e in segments] == list(range(len(segments)))
    return _collect([e.result for e in segments])
