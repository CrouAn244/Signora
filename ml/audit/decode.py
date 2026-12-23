"""Sequential OpenCV decoding; a false read alone does not prove a clean EOF."""

import math
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any


def load_cv() -> Any:
    try:
        import cv2
    except ImportError as error:
        raise ValueError(
            "decoder unavailable: run inventory with the existing dev+app profile"
        ) from error
    return cv2


def positions(count: int) -> list[int]:
    return [min(count - 1, int(count * fraction)) for fraction in (0.25, 0.5, 0.75)]


def dhash(frame: Any, cv: Any) -> str:
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    small = cv.resize(gray, (9, 8), interpolation=cv.INTER_AREA)
    value = 0
    for bit in (small[:, 1:] > small[:, :-1]).flat:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def decode_video(
    path: Path, *, cv: Any = None, hasher: Callable[[Any], str] | None = None
) -> dict[str, Any]:
    if cv is None:
        cv = load_cv()
    if hasher is None:

        def hasher(frame: Any) -> str:
            return dhash(frame, cv)

    result: dict[str, Any] = dict(
        decode_status="open_error",
        backend="unknown",
        codec="unknown",
        fps=None,
        frames_metadata=None,
        frames_decoded=0,
        width=None,
        height=None,
        duration_estimate=None,
        orientation="unknown",
        auto_rotation="unknown",
        dhash=None,
        signature_status="incomplete",
        signature_indices=[],
        signature_indices_expected=[],
        error_code="",
    )

    def open_capture() -> Any:
        # Fix the backend rather than inheriting environment-dependent backend priority.
        if hasattr(cv, "CAP_FFMPEG"):
            return cv.VideoCapture(str(path), cv.CAP_FFMPEG)
        return cv.VideoCapture(str(path))  # Minimal synthetic test doubles.

    try:
        capture = open_capture()
    except Exception:
        result["error_code"] = "decoder_open_exception"
        return result

    def prop(name: str) -> float | None:
        try:
            value = float(capture.get(getattr(cv, name)))
            return value if math.isfinite(value) else None
        except (AttributeError, RuntimeError, ValueError):
            return None

    try:
        if not capture.isOpened():
            result["error_code"] = "open_failed"
            return result
        with suppress(AttributeError, RuntimeError):
            if capture.set(cv.CAP_PROP_ORIENTATION_AUTO, 0):
                result["auto_rotation"] = 0
        with suppress(AttributeError, RuntimeError):
            result["backend"] = capture.getBackendName() or "unknown"
        for key, name in [
            ("frames_metadata", "CAP_PROP_FRAME_COUNT"),
            ("width", "CAP_PROP_FRAME_WIDTH"),
            ("height", "CAP_PROP_FRAME_HEIGHT"),
        ]:
            value = prop(name)
            result[key] = int(value) if value is not None and value > 0 else None
        fps = prop("CAP_PROP_FPS")
        result["fps"] = fps if fps is not None and fps > 0 else None
        # Unsupported properties commonly return zero: report unknown rather than assume support.
        for key, name in [
            ("orientation", "CAP_PROP_ORIENTATION_META"),
            ("auto_rotation", "CAP_PROP_ORIENTATION_AUTO"),
        ]:
            value = prop(name)
            if value:
                result[key] = value
        fourcc = prop("CAP_PROP_FOURCC")
        if fourcc and fourcc > 0:
            result["codec"] = "".join(chr((int(fourcc) >> (8 * i)) & 255) for i in range(4))
        expected = result["frames_metadata"]
        targets = positions(expected) if expected else []
        signatures: dict[int, str] = {}
        read_error = False
        count = 0
        while True:
            try:
                ok, frame = capture.read()
            except Exception:
                read_error = True
                result["error_code"] = "decoder_read_exception"
                break
            if not ok:
                break
            index = count
            count += 1
            if index in targets:
                try:
                    signatures[index] = hasher(frame)
                except Exception:
                    result["error_code"] = "frame_hash_exception"
        result["frames_decoded"] = count
        result["duration_estimate"] = count / result["fps"] if result["fps"] and count else None
        result["decode_status"] = (
            "read_error"
            if read_error
            else "zero_frames"
            if not count
            else "expected_stop"
            if expected == count
            else "unverified_stop"
        )
    finally:
        capture.release()
    if not count:
        return result
    actual_targets = positions(count)
    if targets != actual_targets or any(target not in signatures for target in actual_targets):
        # Count metadata is only a first-pass hint. Re-read sequentially at actual quantiles.
        try:
            second = open_capture()
        except Exception:
            result["signature_indices_expected"] = actual_targets
            return result
        with suppress(AttributeError, RuntimeError):
            second.set(cv.CAP_PROP_ORIENTATION_AUTO, 0)
        signatures = {}
        second_count = 0
        try:
            if second.isOpened():
                while True:
                    ok, frame = second.read()
                    if not ok:
                        break
                    if second_count in actual_targets:
                        signatures[second_count] = hasher(frame)
                    second_count += 1
        except Exception:
            signatures = {}
        finally:
            second.release()
        if second_count != count:
            signatures = {}
    result["signature_indices_expected"] = actual_targets
    result["signature_indices"] = sorted(signatures)
    if all(target in signatures for target in actual_targets):
        result["dhash"] = [signatures[target] for target in actual_targets]
        result["signature_status"] = "complete"
    return result
