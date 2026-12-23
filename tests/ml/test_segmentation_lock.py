"""Cấu hình phân đoạn đã khoá: tune -> tệp theo vai trò -> fingerprint, bundle, chạy lại app."""

import json
from pathlib import Path
from typing import Any

import pytest

from ml.sequences import evaluate as ev
from ml.sequences import tune as tn
from ml.train import segmentation as sg
from ml.train.clips import SyntheticSource
from ml.train.config import RunSpec
from ml.train.runs import read_run, run_fingerprint
from ml.train.segmentation import (
    SegmentationError,
    check_segmentation,
    load_segmentation,
    segmentation_file,
)
from signora.bundle import bundle_digest, load_bundle
from signora.contracts.bundle import SegmentationConfig, Vocabulary
from tests.ml.conftest import tiny_config

CONFIG = tiny_config(max_epochs=1).model_copy(update={"seeds": (0,)})
EVALUATION: Vocabulary = "evaluation-subset"
APP: Vocabulary = "app-demo"


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    target = tmp_path / "configs"
    target.mkdir()
    monkeypatch.setattr(sg, "SEGMENTATION_DIR", target)
    for name in ("START_SPEED", "STOP_RATIO", "MIN_ACTIVE_MS"):
        monkeypatch.setattr(tn, name, getattr(tn, name)[1:2])
    return target


def lock(vocabulary: Vocabulary, **edits: Any) -> Path:
    """Chạy đúng lệnh tune trên dữ liệu tổng hợp, ghi thẳng vào chỗ run_all đọc."""
    path = segmentation_file(vocabulary, "synthetic")
    assert tn.main(["--synthetic", "--vocabulary", vocabulary, "--out", str(path)]) == 0
    if edits:
        data = json.loads(path.read_text("utf-8"))
        path.write_text(json.dumps(data | edits), encoding="utf-8")
    return path


def test_tune_output_is_exactly_what_training_reads(folder: Path) -> None:
    assert load_segmentation(EVALUATION, "synthetic") is None
    path = lock(EVALUATION)
    locked = load_segmentation(EVALUATION, "synthetic")
    assert locked is not None and locked.config.source == "validation"
    assert (locked.model_role, locked.vocabulary) == ("evaluation", EVALUATION)
    assert locked.manifest_sha256 == SyntheticSource().hashes(EVALUATION)[0]
    assert locked.examples_sha256 and locked.examples > 0
    grid = json.loads(path.with_suffix(".grid.json").read_text("utf-8"))
    assert grid[0]["config"] == locked.config.model_dump()
    # evaluation-447 dùng chung tệp của nhánh evaluation, app-demo thì không.
    assert load_segmentation("evaluation-447", "synthetic") == locked
    assert load_segmentation(APP, "synthetic") is None
    # Dữ liệu tổng hợp không bao giờ khoá được cấu hình cho dữ liệu thật.
    assert load_segmentation(EVALUATION, "viesign") is None


def test_file_of_the_wrong_role_kind_or_manifest_is_refused(folder: Path) -> None:
    app = lock(APP).read_text("utf-8")
    segmentation_file(EVALUATION, "synthetic").write_text(app, encoding="utf-8")
    with pytest.raises(SegmentationError, match="evaluation"):
        load_segmentation(EVALUATION, "synthetic")
    lock(EVALUATION, model_role="app_demo")
    with pytest.raises(SegmentationError, match="không hợp lệ"):
        load_segmentation(EVALUATION, "synthetic")
    lock(EVALUATION, examples_source="self_recorded")  # evaluation chỉ dùng SI447
    with pytest.raises(SegmentationError, match="không hợp lệ"):
        load_segmentation(EVALUATION, "synthetic")
    path = segmentation_file(EVALUATION, "viesign")
    path.write_text(lock(EVALUATION).read_text("utf-8"), encoding="utf-8")
    with pytest.raises(SegmentationError, match="synthetic"):
        load_segmentation(EVALUATION, "viesign")
    lock(EVALUATION, manifest_sha256="0" * 64)
    load_segmentation(EVALUATION, "synthetic")
    with pytest.raises(SegmentationError, match="manifest"):
        check_segmentation(SyntheticSource(), ("evaluation-447",))


def test_bare_config_file_is_refused(folder: Path) -> None:
    bare = SegmentationConfig(source="validation").model_dump_json()
    segmentation_file(APP, "synthetic").write_text(bare, encoding="utf-8")
    with pytest.raises(SegmentationError, match="không hợp lệ"):
        load_segmentation(APP, "synthetic")


def test_each_file_only_moves_the_fingerprint_of_its_own_branch(folder: Path) -> None:
    def prints() -> list[str]:
        return [
            run_fingerprint(RunSpec(v, "svm", 0), CONFIG, "synthetic", ("a", "b"))
            for v in (EVALUATION, "evaluation-447", APP)
        ]

    start = prints()
    lock(APP)
    after_app = prints()
    assert [a == b for a, b in zip(start, after_app, strict=True)] == [True, True, False]
    lock(EVALUATION)
    after_both = prints()
    assert [a == b for a, b in zip(after_app, after_both, strict=True)] == [False, False, True]


def test_app_can_be_redone_alone_after_locking_its_segmentation(
    folder: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("torch")
    from ml.eval.freeze import freeze
    from tests.ml.test_experiment import ALL, go

    root, source = tmp_path / "runs", SyntheticSource()
    first = go(root, source, config=CONFIG)
    app = next(name for name in first if name.startswith("app-demo/"))
    before = {p: p.stat().st_mtime_ns for p in root.glob("evaluation-*/*/run.json")}
    old = bundle_digest(root / app / "bundle")

    lock(APP)
    capsys.readouterr()
    assert go(root, source, config=CONFIG)["app-demo"] == "failed"
    assert "--redo-app-demo" in capsys.readouterr().out
    assert bundle_digest(root / app / "bundle") == old

    again = go(root, source, config=CONFIG, redo_app=True)
    assert again == first
    locked = load_segmentation(APP, "synthetic")
    assert locked is not None
    assert load_bundle(root / app / "bundle").manifest.segmentation == locked.config
    record = read_run(root, RunSpec(APP, app.split("/")[1].split("-seed")[0], 0))
    assert record is not None and record["segmentation"] == locked.model_dump(mode="json")
    # evaluation không train lại, không nhận ngưỡng app; bản app cũ được giữ lại, không xoá.
    assert before == {p: p.stat().st_mtime_ns for p in root.glob("evaluation-*/*/run.json")}
    svm = load_bundle(root / "evaluation-subset/svm-seed0/bundle").manifest
    assert svm.segmentation == SegmentationConfig()
    kept = list((root / "app-demo" / "superseded").glob("*/bundle"))
    assert [bundle_digest(path) for path in kept] == [old]
    assert go(root, source, config=CONFIG, redo_app=True) == first  # không làm lại lần nữa
    assert len(list((root / "app-demo" / "superseded").iterdir())) == 1
    assert freeze(source, root, CONFIG)["missing"] == []
    assert ALL[2] == APP


def test_scoring_sequences_refuses_a_config_of_the_other_branch(folder: Path) -> None:
    path = lock(APP)
    arguments = ["--synthetic", "--role", "val", "--config", str(path), "--vocabulary"]
    assert ev.main([*arguments, APP]) == 0
    with pytest.raises(SystemExit, match="app_demo"):
        ev.main([*arguments, EVALUATION])
