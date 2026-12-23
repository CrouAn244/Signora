import json
from pathlib import Path

import numpy as np
import pytest

from signora.keypoints import (
    CacheError,
    cache,
    read_cache,
    read_cache_meta,
    write_cache,
)
from tests.keypoints.kp_fixtures import fake_video

SHA = "a" * 64


def test_round_trip_maps_to_same_kp_v1(tmp_path: Path) -> None:
    video = fake_video()
    path = tmp_path / "có dấu" / "A0001.npz"
    write_cache(path, video, SHA, {"video_id": "A0001", "cache_schema": "giả"})
    cached = read_cache(path, SHA)
    for name, value in video.raw.items():
        np.testing.assert_array_equal(cached.raw[name], value)
    arrays = cached.arrays()
    np.testing.assert_array_equal(arrays.points, video.arrays.points)
    np.testing.assert_array_equal(arrays.mask, video.arrays.mask)
    np.testing.assert_array_equal(arrays.t_ms, video.arrays.t_ms)
    assert (arrays.width, arrays.height) == (640, 480)
    assert cached.meta["video_id"] == "A0001"
    assert cached.meta["cache_schema"] == cache.CACHE_SCHEMA  # khoá không bị extra ghi đè
    assert [p.name for p in path.parent.iterdir()] == ["A0001.npz"]


@pytest.mark.parametrize("name", ["CACHE_SCHEMA", "EXTRACTOR_VERSION", "ASSET_SHA256"])
def test_stale_key_is_not_a_hit(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "a.npz"
    write_cache(path, fake_video(), SHA)
    monkeypatch.setattr(cache, name, "phiên bản khác")
    for read in (read_cache, read_cache_meta):
        with pytest.raises(CacheError, match="lệch"):
            read(path, SHA)


def test_wrong_source_missing_and_truncated(tmp_path: Path) -> None:
    path = tmp_path / "a.npz"
    write_cache(path, fake_video(), SHA)
    with pytest.raises(CacheError, match="source_sha256"):
        read_cache(path, "b" * 64)
    path.write_bytes(path.read_bytes()[:-200])
    for target in (path, tmp_path / "none.npz"):
        with pytest.raises(CacheError):
            read_cache(target)


def test_failed_write_leaves_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: object) -> None:
        raise OSError("mất điện")

    monkeypatch.setattr("signora.keypoints.cache.os.replace", fail)
    with pytest.raises(OSError, match="mất điện"):
        write_cache(tmp_path / "a.npz", fake_video(), SHA)
    assert list(tmp_path.iterdir()) == []


def test_tampered_arrays_are_rejected(tmp_path: Path) -> None:
    video = fake_video()
    meta = {**cache.cache_key(SHA), "width": 640, "height": 480}
    good = {"meta": np.array(json.dumps(meta)), "t_ms": video.arrays.t_ms, **video.raw}
    for change in (
        {"t_ms": np.zeros(5, np.int64)},
        {"face": video.raw["face"][:4]},
        {"left_hand": video.raw["left_hand"].astype(np.float64)},
    ):
        path = tmp_path / "x.npz"
        np.savez(path, allow_pickle=False, **(good | change))
        with pytest.raises(CacheError):
            read_cache(path, SHA)
