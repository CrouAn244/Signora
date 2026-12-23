"""Mã hoá điểm và mask trên dây (kp-v1): float32 little-endian + bitset, base64 chuẩn."""

import base64
import binascii
from typing import Any

import numpy as np
from numpy.typing import NDArray

SCHEMA_VERSION = "kp-v1"

# Thứ tự 67 điểm: 0-24 pose MediaPipe (0-24), 25-45 tay trái, 46-66 tay phải.
# Trái/phải là tay thật của người ký hiệu, trích từ frame CHƯA lật gương.
NUM_POSE = 25
NUM_HAND = 21
NUM_POINTS = NUM_POSE + 2 * NUM_HAND
POSE_SLICE = slice(0, NUM_POSE)
LEFT_HAND_SLICE = slice(NUM_POSE, NUM_POSE + NUM_HAND)
RIGHT_HAND_SLICE = slice(NUM_POSE + NUM_HAND, NUM_POINTS)

POINT_BYTES = NUM_POINTS * 3 * 4
MASK_BYTES = (NUM_POINTS + 7) // 8

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]


class CodecError(ValueError):
    """Payload điểm hoặc mask không đúng kp-v1."""


def _decode_base64(text: str, expected: int, name: str) -> bytes:
    if len(text) != 4 * ((expected + 2) // 3):
        raise CodecError(f"{name}: sai độ dài base64")
    try:
        raw = base64.b64decode(text.encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError) as error:
        raise CodecError(f"{name}: base64 không hợp lệ") from error
    if len(raw) != expected:
        raise CodecError(f"{name}: cần {expected} byte, nhận {len(raw)}")
    if base64.b64encode(raw).decode("ascii") != text:
        raise CodecError(f"{name}: base64 không ở dạng chuẩn")
    return raw


def encode_points(points: NDArray[Any]) -> str:
    array = np.asarray(points, dtype="<f4")
    if array.shape != (NUM_POINTS, 3):
        raise CodecError(f"points: cần shape ({NUM_POINTS}, 3), nhận {array.shape}")
    if not np.isfinite(array).all():
        raise CodecError("points: có NaN hoặc Inf")
    return base64.b64encode(array.tobytes(order="C")).decode("ascii")


def decode_points(text: str) -> FloatArray:
    raw = _decode_base64(text, POINT_BYTES, "points_b64")
    array = np.frombuffer(raw, dtype="<f4").reshape(NUM_POINTS, 3).astype(np.float32)
    if not np.isfinite(array).all():
        raise CodecError("points_b64: có NaN hoặc Inf")
    return array


def encode_mask(mask: NDArray[Any]) -> str:
    array = np.asarray(mask)
    if array.shape != (NUM_POINTS,) or array.dtype != np.bool_:
        raise CodecError(f"mask: cần bool ({NUM_POINTS},)")
    return base64.b64encode(np.packbits(array, bitorder="little").tobytes()).decode("ascii")


def decode_mask(text: str) -> BoolArray:
    raw = _decode_base64(text, MASK_BYTES, "mask_b64")
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")
    if bits[NUM_POINTS:].any():
        raise CodecError("mask_b64: bit dư phải bằng 0")
    return bits[:NUM_POINTS].astype(np.bool_)
