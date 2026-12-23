import base64
import json
import struct
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from scripts.contract_schemas import CONTRACTS, FOLDER, build, render
from signora.contracts.bundle import BundleManifest, Label, SegmentationConfig, Threshold
from signora.contracts.codec import (
    NUM_POINTS,
    CodecError,
    decode_mask,
    decode_points,
    encode_mask,
    encode_points,
)
from signora.contracts.lookup import IllustrationSet, Match
from signora.contracts.results import SegmentResult, VersionInfo, incompatibilities
from signora.contracts.sequence import (
    MAX_CHUNK_FRAMES,
    MAX_REST_BODY_BYTES,
    MAX_REST_FRAMES,
    MAX_WS_MESSAGE_BYTES,
    KeypointArrays,
    KeypointSequence,
    decode_frames,
    encode_frames,
)
from signora.contracts.stream import CLIENT_MESSAGE, Frames


def arrays(frames: int, seed: int = 0) -> KeypointArrays:
    rng = np.random.default_rng(seed)
    mask = rng.random((frames, NUM_POINTS)) > 0.3
    points = rng.normal(size=(frames, NUM_POINTS, 3)).astype(np.float32)
    points[~mask] = 0
    return KeypointArrays(points, mask, np.arange(frames, dtype=np.int64) * 33, 1280, 720)


def test_points_match_independent_little_endian_vector() -> None:
    values = [0.0] * (NUM_POINTS * 3)
    values[0], values[4], values[-1] = 1.5, -2.25, 1e-7
    expected = base64.b64encode(struct.pack(f"<{len(values)}f", *values)).decode()
    points = np.array(values, dtype=np.float32).reshape(NUM_POINTS, 3)
    assert encode_points(points) == expected
    assert np.array_equal(decode_points(expected), points)


@pytest.mark.parametrize(
    ("index", "raw"),
    [(0, b"\x01" + b"\0" * 8), (8, b"\0\x01" + b"\0" * 7), (66, b"\0" * 8 + b"\x04")],
)
def test_mask_bit_order(index: int, raw: bytes) -> None:
    mask = np.zeros(NUM_POINTS, dtype=np.bool_)
    mask[index] = True
    assert encode_mask(mask) == base64.b64encode(raw).decode()
    assert np.array_equal(decode_mask(base64.b64encode(raw).decode()), mask)


@pytest.mark.parametrize(
    "text",
    [
        base64.b64encode(b"\0" * 8 + b"\x08").decode(),  # bit dư
        base64.b64encode(b"\0" * 8).decode(),  # thiếu byte
        "!" * 12,
        "AAAAAAAAAAA",
        "ệ" * 12,
    ],
)
def test_bad_mask_rejected(text: str) -> None:
    with pytest.raises(CodecError):
        decode_mask(text)


POINTS = base64.b64encode(b"\0" * (NUM_POINTS * 12)).decode()


@pytest.mark.parametrize(
    "text",
    [
        base64.b64encode(b"\0" * (NUM_POINTS * 12 - 1)).decode(),  # thiếu 1 byte, chuỗi vẫn đủ dài
        base64.b64encode(b"\0" * (NUM_POINTS * 12 + 1)).decode(),
        base64.b64encode(b"\0" * (NUM_POINTS * 12 - 12)).decode(),  # thiếu trọn một điểm
        POINTS[:-1],
        POINTS + "=",
        "=" + POINTS[1:],
        POINTS[:-2] + "=A",
        POINTS[:-1] + "\n",
    ],
)
def test_bad_points_padding_or_size_rejected(text: str) -> None:
    assert not decode_points(POINTS).any()
    with pytest.raises(CodecError, match="points_b64"):
        decode_points(text)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_non_finite_points_rejected(value: float) -> None:
    raw = struct.pack(f"<{NUM_POINTS * 3}f", value, *([0.0] * (NUM_POINTS * 3 - 1)))
    with pytest.raises(CodecError):
        decode_points(base64.b64encode(raw).decode())


def test_sequence_round_trip_is_exact() -> None:
    source = arrays(20)
    sequence = KeypointSequence(
        extractor_version="x", fps_nominal=30, width=1280, height=720, frames=encode_frames(source)
    )
    parsed = KeypointSequence.model_validate_json(sequence.model_dump_json())
    result = decode_frames(parsed.frames, parsed.width, parsed.height)
    assert np.array_equal(result.points, source.points)
    assert np.array_equal(result.mask, source.mask)
    assert np.array_equal(result.t_ms, source.t_ms)


def test_worst_case_sizes_fit_limits() -> None:
    base = arrays(1)
    frame = encode_frames(base)[0].model_dump()
    big = [dict(frame, seq=10**9 + i, t_ms=10**9 + i) for i in range(MAX_REST_FRAMES)]
    body: dict[str, Any] = {
        "extractor_version": "x" * 128,
        "fps_nominal": 59.94005994005994,
        "width": 3840,
        "height": 2160,
        "frames": big,
    }
    assert len(json.dumps(body)) < MAX_REST_BODY_BYTES
    chunk = {"type": "frames", "session_id": "s" * 64, "frames": big[:MAX_CHUNK_FRAMES]}
    assert len(json.dumps(chunk)) < MAX_WS_MESSAGE_BYTES
    KeypointSequence.model_validate(body)
    with pytest.raises(ValidationError):
        KeypointSequence.model_validate({**body, "frames": [*big, dict(frame, seq=2 * 10**9)]})


@pytest.mark.parametrize("field", ["seq", "t_ms"])
def test_order_must_increase(field: str) -> None:
    frames = [f.model_dump() for f in encode_frames(arrays(3))]
    frames[2][field] = frames[1][field]
    with pytest.raises(ValidationError, match=field):
        KeypointSequence.model_validate(
            {"extractor_version": "x", "fps_nominal": 30, "width": 1, "height": 1, "frames": frames}
        )


def test_arrays_reject_bad_input() -> None:
    good = arrays(3)
    with pytest.raises(ValueError, match="t_ms"):
        KeypointArrays(good.points, good.mask, np.array([0, 5, 5]), 1, 1)
    with pytest.raises(ValueError, match="shape"):
        KeypointArrays(good.points[:2], good.mask, good.t_ms, 1, 1)


TOP = {"label_id": 1, "label_vi": "nhà", "score": 0.9, "data_tier": "core_si447"}
BASE: dict[str, Any] = {
    "session_id": "s1",
    "segment_id": 0,
    "t_start_ms": 0,
    "t_end_ms": 10,
    "bundle_version": "b",
    "model_role": "evaluation",
}


@pytest.mark.parametrize(
    ("extra", "valid"),
    [
        ({"status": "accepted", **TOP, "top_k": [TOP]}, True),
        ({"status": "accepted", "top_k": [TOP]}, False),
        ({"status": "accepted", **TOP, "label_id": 2, "top_k": [TOP]}, False),
        ({"status": "uncertain", "score": 0.2, "top_k": [TOP]}, True),
        ({"status": "uncertain", **TOP, "top_k": [TOP]}, False),
        ({"status": "uncertain"}, False),
        ({"status": "invalid_input", "reason": "quá ngắn"}, True),
        ({"status": "invalid_input", "top_k": [TOP]}, False),
        ({"status": "invalid_input", "t_start_ms": 11}, False),
    ],
)
def test_segment_status_rules(extra: dict[str, Any], valid: bool) -> None:
    if valid:
        SegmentResult.model_validate({**BASE, **extra})
    else:
        with pytest.raises(ValidationError):
            SegmentResult.model_validate({**BASE, **extra})


def test_version_matrix() -> None:
    info = VersionInfo(
        extractor_version="mp",
        bundle_version="b",
        model_role="app_demo",
        vocabulary_version="v",
        vocabulary_size=2,
        training_manifest_hash="h",
    )
    ok = {"client_version": "1.0", "schema_version": "kp-v1", "extractor_version": "mp"}
    assert incompatibilities(info, **ok) == []
    for key in ok:
        assert len(incompatibilities(info, **{**ok, key: "khác"})) == 1


def test_client_message_discriminated_and_strict() -> None:
    message = Frames(session_id="s1", frames=encode_frames(arrays(2)))
    assert CLIENT_MESSAGE.validate_json(message.model_dump_json()) == message
    with pytest.raises(ValidationError):
        CLIENT_MESSAGE.validate_python({"type": "end", "session_id": "s1", "thừa": 1})
    with pytest.raises(ValidationError):
        CLIENT_MESSAGE.validate_python({"type": "lạ"})


def test_schema_files_match_contracts() -> None:
    """Đỏ thì chạy lại python scripts/contract_schemas.py và xem client có bị ảnh hưởng không."""
    saved = {path.name: path.read_text(encoding="utf-8") for path in FOLDER.glob("*.json")}
    assert saved == {f"{name}.schema.json": render(name) for name in CONTRACTS}


def test_schema_requires_message_type_like_the_server() -> None:
    definitions = build("stream")["$defs"]
    assert set(definitions["End"]["required"]) == {"type", "session_id"}
    with pytest.raises(ValidationError):
        CLIENT_MESSAGE.validate_python({"session_id": "s1"})
    for name in ("ClientMessage", "ServerMessage"):
        for option in definitions[name]["oneOf"]:
            assert "type" in definitions[option["$ref"].rsplit("/", 1)[1]]["required"]


def test_candidates_always_need_confirmation() -> None:
    entry = {"entry_id": "e", "label_vi": "nhà", "attribution": "a", "rights_status": "r"}
    match = {"start": 0, "end": 3, "text": "nhà", "label_vi": "nhà", "score": 1.0}
    with pytest.raises(ValidationError):
        Match.model_validate(
            {**match, "match_type": "semantic", "needs_confirmation": False, "variants": [entry]}
        )


def test_illustration_set_must_be_complete() -> None:
    step = {"step_index": 1, "step_count": 2, "description_vi": "x", "image_url": "/a"}
    with pytest.raises(ValidationError):
        IllustrationSet.model_validate({"illustration_set_version": "1", "steps": [step]})


def manifest(**changes: Any) -> BundleManifest:
    values: dict[str, Any] = {
        "bundle_version": "eval-1",
        "model_role": "evaluation",
        "vocabulary": "evaluation-subset",
        "vocabulary_version": "v1",
        "model_kind": "svm",
        "model_config_json": {},
        "extractor_version": "mp",
        "extractor_asset_sha256": "0" * 64,
        "training_manifest_hash": "h",
        "labels": [
            Label(label_id=i, source_label=f"l_{i}", label_vi=f"l {i}", data_tier="core_si447")
            for i in range(2)
        ],
        "threshold": Threshold(
            accept_score=0.5, score_rule="max_softmax", source="heuristic", note="test"
        ),
        "segmentation": SegmentationConfig(),
        "seed": 0,
        "code_sha": "abc",
        "files": {},
    }
    return BundleManifest.model_validate({**values, **changes})


def test_bundle_role_and_vocabulary_must_agree() -> None:
    assert manifest().version_info().vocabulary_size == 2
    with pytest.raises(ValidationError):
        manifest(model_role="app_demo")
    low = Label(label_id=1, source_label="b", label_vi="b", data_tier="supplemental_low_data")
    with pytest.raises(ValidationError):
        manifest(labels=[manifest().labels[0], low])
    with pytest.raises(ValidationError):
        manifest(labels=[manifest().labels[1]] * 2)


def test_segmentation_hysteresis_checked() -> None:
    with pytest.raises(ValidationError):
        SegmentationConfig(start_speed=0.1, stop_speed=0.2)
