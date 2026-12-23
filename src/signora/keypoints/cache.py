"""Cache landmark đầy đủ của một clip (.npz). Schema độc lập với kp-v1; không chứa ảnh.

Toạ độ là dữ liệu dẫn xuất từ người thật: chỉ lưu ngoài Git và ngoài data/.
"""

import json
import os
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from signora.contracts.codec import IntArray
from signora.contracts.sequence import KeypointArrays
from signora.keypoints.extractor import ASSET_SHA256
from signora.keypoints.landmarks import EXTRACTOR_VERSION, RAW_SHAPES, RawLandmarks, project
from signora.keypoints.video import ExtractedVideo

CACHE_SCHEMA = "holistic-cache-v1"


class CacheError(ValueError):
    """Tệp cache hỏng hoặc không khớp khoá."""


@dataclass(frozen=True, slots=True)
class CachedClip:
    meta: dict[str, Any]
    t_ms: IntArray
    raw: RawLandmarks

    def arrays(self) -> KeypointArrays:
        """Ánh xạ cache → kp-v1, cùng hàm project() với đường camera."""
        points, mask = project(self.raw)
        return KeypointArrays(points, mask, self.t_ms, self.meta["width"], self.meta["height"])


def cache_key(source_sha256: str) -> dict[str, str]:
    return {
        "cache_schema": CACHE_SCHEMA,
        "extractor_version": EXTRACTOR_VERSION,
        "asset_sha256": ASSET_SHA256,
        "source_sha256": source_sha256,
    }


def write_cache(
    path: Path, video: ExtractedVideo, source_sha256: str, extra: dict[str, Any] | None = None
) -> None:
    """Ghi atomic: tệp đích hoặc đủ hoặc không có."""
    meta = {
        **(extra or {}),
        **cache_key(source_sha256),
        "width": video.arrays.width,
        "height": video.arrays.height,
        "fps_nominal": video.fps_nominal,
        "timestamp_source": video.timestamp_source,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                allow_pickle=False,
                meta=np.array(json.dumps(meta, ensure_ascii=False, sort_keys=True)),
                t_ms=video.arrays.t_ms,
                **video.raw,
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _check_key(meta: dict[str, Any], source_sha256: str | None) -> None:
    expected = cache_key(source_sha256 or str(meta.get("source_sha256")))
    for name, value in expected.items():
        if meta.get(name) != value:
            raise CacheError(f"cache lệch {name}: {meta.get(name)!r}, cần {value!r}")


def _load_meta(data: Any, source_sha256: str | None) -> dict[str, Any]:
    meta: dict[str, Any] = json.loads(str(data["meta"]))
    _check_key(meta, source_sha256)
    return meta


# Lỗi numpy/zip/json gặp phải khi tệp bị cắt cụt hoặc hỏng.
_BROKEN = (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile, zlib.error)


def read_cache_meta(path: Path, source_sha256: str | None = None) -> dict[str, Any]:
    """Chỉ đọc metadata và kiểm khoá (nhanh, không kiểm toàn vẹn mảng)."""
    try:
        with np.load(path, allow_pickle=False) as data:
            return _load_meta(data, source_sha256)
    except CacheError:
        raise
    except _BROKEN as error:
        raise CacheError(f"không đọc được cache {path.name}: {error}") from error


def read_cache(path: Path, source_sha256: str | None = None) -> CachedClip:
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = _load_meta(data, source_sha256)
            t_ms = data["t_ms"]
            raw = {name: data[name] for name in RAW_SHAPES}
    except CacheError:
        raise
    except _BROKEN as error:
        raise CacheError(f"không đọc được cache {path.name}: {error}") from error
    if t_ms.dtype != np.int64 or t_ms.ndim != 1:
        raise CacheError("t_ms sai kiểu hoặc shape")
    for name, shape in RAW_SHAPES.items():
        if raw[name].dtype != np.float32 or raw[name].shape != (len(t_ms), *shape):
            raise CacheError(f"{name} sai kiểu hoặc shape")
    clip = CachedClip(meta, t_ms, raw)
    try:
        clip.arrays()
    except (KeyError, ValueError) as error:
        raise CacheError(f"cache không chiếu được về kp-v1: {error}") from error
    return clip
