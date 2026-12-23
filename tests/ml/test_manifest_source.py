"""Ghép với ml.data và signora.keypoints: manifest canonical tổng hợp + cache keypoint tổng hợp."""

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml.train.clips import ManifestSource
from ml.train.synthetic import make_sequence
from signora.contracts.codec import LEFT_HAND_SLICE, NUM_POSE, RIGHT_HAND_SLICE
from signora.contracts.sequence import KeypointArrays
from tests.ml.conftest import tiny_config

keypoints: Any = pytest.importorskip("signora.keypoints")
manifests: Any = pytest.importorskip("ml.data.manifests")
guards: Any = pytest.importorskip("ml.data.guards")
viesign: Any = pytest.importorskip("ml.data.viesign")
if not hasattr(keypoints, "write_cache"):
    pytest.skip("signora.keypoints chưa có mã trên nhánh này", allow_module_level=True)

CORE = ("lõi_a", "lõi_b", "lõi_c")
FEATURES = (tiny_config().features("svm"), tiny_config().features("gru"))


def _clip(video_id: str, label: str, signer: str, row: str, part: str) -> Any:
    sha = hashlib.sha256(video_id.encode()).hexdigest()
    return viesign.Clip(video_id, f"{video_id}.mp4", sha, label, signer, row, part, "x.csv", "s")


def _catalog() -> dict[str, Any]:
    clips = []
    for label in CORE:
        for signer in ("1", "2", "3", "4"):
            clips += [
                _clip(f"{label}-{signer}-{i}", label, signer, "train", "train") for i in range(6)
            ]
        clips += [
            _clip(f"{label}-v{s}-{i}", label, s, "val", "val")
            for s in ("11", "12")
            for i in range(4)
        ]
        clips += [_clip(f"{label}-t{i}", label, "21", "test", "test") for i in range(2)]
    clips += [
        _clip("hiem-train", "hiếm", "1", "train", "train"),
        _clip("hiem-val", "hiếm", "11", "val", "val"),
        _clip("hiem-test", "hiếm", "21", "test", "test"),
        _clip("ban-1", "bạn", "1", "excluded", "train"),
        _clip("ban-11", "bạn", "11", "excluded", "val"),
        _clip("uong-1", "uống", "1", "excluded", "train"),
        _clip("uong-21", "uống", "21", "excluded", "test"),
        _clip("chua-gan", "uống", "99", "excluded", "unknown"),
    ]
    clips += [_clip(f"la{i}-v", f"lạ_{i}", "12", "excluded", "val") for i in range(4)]
    clips += [_clip(f"la{i}-t", f"lạ_{i + 4}", "21", "excluded", "test") for i in range(4)]
    return {c.video_id: c for c in clips}


def _write(root: Path, clip: Any, arrays: KeypointArrays) -> None:
    frames = len(arrays)
    raw = {
        name: np.full((frames, *shape), np.nan, dtype=np.float32)
        for name, shape in keypoints.RAW_SHAPES.items()
    }
    raw["pose"][:, :NUM_POSE] = arrays.points[:, :NUM_POSE]
    raw["pose_visibility"][:] = 1
    values = np.where(arrays.mask[..., None], arrays.points, np.nan)
    raw["left_hand"], raw["right_hand"] = values[:, LEFT_HAND_SLICE], values[:, RIGHT_HAND_SLICE]
    video = keypoints.ExtractedVideo(arrays, 30.0, raw, "decoder", None)
    path = root / keypoints.CACHE_SCHEMA / clip.signer_partition / f"{clip.video_id}.npz"
    keypoints.write_cache(path, video, clip.sha256)


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, dict[str, Any]]:
    root = tmp_path_factory.mktemp("nguồn")
    catalog = _catalog()
    (root / "manifests").mkdir()
    for name, data in manifests.build(catalog).items():
        (root / "manifests" / name).write_bytes(data)
    names = sorted({clip.label for clip in catalog.values()})
    rng = np.random.default_rng(0)
    for clip in catalog.values():
        if clip.signer_partition != "unknown":
            _write(root / "cache", clip, make_sequence(names.index(clip.label), rng))
    return root / "cache", root / "manifests", catalog


def test_learning_sets_follow_the_manifest(world: tuple[Path, Path, dict[str, Any]]) -> None:
    cache, directory, catalog = world
    source = ManifestSource(cache, directory, catalog)
    for vocabulary in ("evaluation-447", "evaluation-subset", "app-demo"):
        manifest = manifests.load_manifest(vocabulary, directory)
        sets = source.learning(vocabulary, FEATURES)
        for part in ("train", "val", "unknown_val"):
            rows = manifest.rows(part)
            expected = [-1 if row.label_id is None else row.label_id for row in rows]
            for clips, config in zip(
                (getattr(sets, part).svm, getattr(sets, part).network), FEATURES, strict=True
            ):
                assert clips.labels.tolist() == expected
                assert clips.valid.all()
                assert clips.points.shape[:2] == (len(rows), config.frames)
        assert sets.manifest_sha256 == manifest.sha256 == source.hashes(vocabulary)[0]
        assert sets.extractor_version == keypoints.EXTRACTOR_VERSION


def test_app_final_fit_keeps_an_independent_dev_part(
    world: tuple[Path, Path, dict[str, Any]],
) -> None:
    cache, directory, catalog = world
    sets = ManifestSource(cache, directory, catalog).learning("app-demo", FEATURES)
    manifest = manifests.load_manifest("app-demo", directory)
    val = manifest.rows("val")
    assert sets.refit is not None and sets.refit_val is not None
    moved = sum(row.partition == "train" for row in val)
    assert len(sets.refit.svm.labels) == len(manifest.rows("train")) + moved
    assert len(sets.refit_val.svm.labels) == len(val) - moved


def test_guard_rejects_a_manifest_that_leaks_test_signers(
    world: tuple[Path, Path, dict[str, Any]],
) -> None:
    """Danh mục nói signer 1 thuộc test: manifest cũ còn dùng người đó để học phải bị chặn."""
    cache, directory, catalog = world
    stolen = {
        key: _clip(key, c.label, c.signer, "test", "test") if c.signer == "1" else c
        for key, c in catalog.items()
    }
    with pytest.raises(guards.LeakageError):
        ManifestSource(cache, directory, stolen).learning("evaluation-subset", FEATURES)


def test_missing_cache_is_an_error_not_a_smaller_dataset(
    world: tuple[Path, Path, dict[str, Any]], tmp_path: Path
) -> None:
    _, directory, catalog = world
    with pytest.raises(FileNotFoundError, match="thiếu cache"):
        ManifestSource(tmp_path, directory, catalog).learning("evaluation-subset", FEATURES)


def test_test_clips_come_only_from_test_signers(world: tuple[Path, Path, dict[str, Any]]) -> None:
    cache, directory, catalog = world
    data = ManifestSource(cache, directory, catalog).test("app-demo")
    manifest = manifests.load_manifest("app-demo", directory)
    assert [c.label_id for c in data.known] == [r.label_id for r in manifest.rows("test")]
    assert {c.signer for c in data.known + data.unknown} == {"21"}
    assert all(c.label_id is None for c in data.unknown) and data.unknown


def test_run_all_trains_on_the_manifest_source(
    world: tuple[Path, Path, dict[str, Any]], tmp_path: Path
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    import json

    from ml.train.run_all import run_all

    cache, directory, catalog = world
    source = ManifestSource(cache, directory, catalog)
    known, unknown = source.hashes("evaluation-subset")
    gate = tmp_path / "GATE_OPEN.json"
    signature = {"evaluation-subset": {"sha256": known, "unknown_sha256": unknown}}
    gate.write_text(
        json.dumps(
            {
                "gate": "SN-003",
                "approved_by": "test",
                "approved_at": "2026-12-24",
                "manifests": signature,
            }
        ),
        encoding="utf-8",
    )
    config = tiny_config().model_copy(update={"seeds": (0,)})
    status = run_all(
        source,
        ["evaluation-subset"],
        root=tmp_path / "runs",
        config=config,
        sha="s",
        device="cpu",
        tracker=None,
        gate=gate,
    )
    assert set(status.values()) == {"done"}
