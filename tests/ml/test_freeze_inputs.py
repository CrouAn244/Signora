"""Freeze khoá cả tệp chuỗi, video tự quay, phân đoạn; kết quả chuỗi vào bảng cuối (SN-036)."""

import csv
import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml.eval import freeze as fz
from ml.eval.freeze import FreezeError, freeze, load_freeze
from ml.sequences import evaluate as ev
from ml.sequences import manifest as sm
from ml.sequences.annotations import Annotation, ClipInfo, save_annotation
from ml.sequences.synthetic import synthetic_examples
from ml.train import segmentation as sg
from ml.train.clips import LearningSets, SyntheticSource, TestClips
from ml.train.config import digest
from ml.train.memory import PeakRam
from ml.train.synthetic import make_sequence
from signora.contracts.bundle import SegmentationConfig, Vocabulary
from signora.features import FeatureConfig
from tests.ml.conftest import SOURCE, tiny_config

pytest.importorskip("sklearn")

from ml.eval.score_test import score_test

RUN = "evaluation-subset/svm-seed0"


class FileSource:
    """Dữ liệu tổng hợp nhưng chuỗi ghép đọc từ tệp jsonl, như ManifestSource."""

    kind = "synthetic"

    def hashes(self, vocabulary: Vocabulary) -> tuple[str, str]:
        return SOURCE.hashes(vocabulary)

    def check(self, vocabulary: Vocabulary) -> None: ...

    def learning(self, vocabulary: Vocabulary, features: Sequence[FeatureConfig]) -> LearningSets:
        raise AssertionError("không được đọc dữ liệu học")

    def test(self, vocabulary: Vocabulary) -> TestClips:
        return SOURCE.test(vocabulary)


@pytest.fixture
def root(svm_only: Path, tmp_path: Path) -> Path:
    target = tmp_path / "runs"
    shutil.copytree(svm_only, target)
    return target


def lock(root: Path, source: Any = SOURCE, **options: Any) -> dict[str, Any]:
    return freeze(source, root, tiny_config(), "chỉ kiểm mã", **options)


@pytest.fixture
def recorded(tmp_path: Path) -> tuple[Path, Path]:
    """Hai buổi tổng hợp: một val, một test."""
    marks, videos = tmp_path / "mốc.csv", tmp_path / "video"
    videos.mkdir()
    for name, split in (("a.mp4", "val"), ("b.mp4", "test")):
        (videos / name).write_bytes(name.encode())
        annotation = Annotation(ClipInfo(name, "p1", split, split, "an"))
        annotation.add(300, 1700)
        save_annotation(marks, annotation)
    return marks, videos


# --- khoá ----------------------------------------------------------------------------------


def test_freeze_records_every_input_and_what_is_absent(root: Path) -> None:
    frozen = lock(root)
    assert set(frozen["sequences"]) == {f"{v}.{r}" for v, r in sm.PUBLISHED}
    assert all(len(value) == 64 for value in frozen["sequences"].values())
    assert frozen["tolerance_ms"] == 300
    assert frozen["recordings"] == {"present": False, "note": fz.NO_RECORDINGS}
    assert set(frozen["segmentation"]) == {"evaluation", "app_demo"}
    heuristic = frozen["segmentation"]["evaluation"]
    assert heuristic["locked_choice_sha256"] is None
    assert heuristic["config"]["source"] == "heuristic"
    assert [run["model_role"] for run in frozen["runs"]] == ["evaluation"]
    assert frozen["runs"][0]["segmentation"] == heuristic["config"]
    # 2 vocab x (1 SVM + 3 mạng x 2 seed) + app-demo chưa chọn được kiến trúc
    assert len(frozen["planned"]) == 15 and frozen["planned"][-1] == "app-demo"
    assert set(frozen["missing"]) == set(frozen["planned"]) - {RUN}
    assert frozen["budget"] == tiny_config().budget.model_dump()
    assert load_freeze(root, SOURCE) == frozen


@pytest.mark.parametrize("name", ["evaluation-subset.test", "app-demo.val"])
def test_sequence_file_changed_after_freeze_stops_scoring(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    folder = tmp_path / "sequences"
    shutil.copytree(sm.SEQUENCE_DIR, folder)
    monkeypatch.setattr(sm, "SEQUENCE_DIR", folder)
    source = FileSource()
    lock(root, source)
    load_freeze(root, source)
    path = folder / f"{name}.jsonl"
    path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[:-1]))  # bớt một chuỗi
    with pytest.raises(FreezeError, match=name):
        score_test(source, root, "sha")
    assert not (root / "test-access.jsonl").exists() and not (root / "test").exists()
    path.unlink()
    with pytest.raises(FreezeError, match=name):
        load_freeze(root, source)


def test_sequence_file_with_foreign_clips_cannot_be_frozen(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "sequences"
    shutil.copytree(sm.SEQUENCE_DIR, folder)
    monkeypatch.setattr(sm, "SEQUENCE_DIR", folder)
    shutil.copyfile(folder / "app-demo.test.jsonl", folder / "app-demo.val.jsonl")
    with pytest.raises(FreezeError, match=r"app-demo\.val"):
        lock(root, FileSource())
    assert not (root / "freeze.json").exists()


def test_segmentation_locked_after_freeze_is_rejected(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sg, "SEGMENTATION_DIR", tmp_path)
    lock(root)
    choice = sg.SegmentationChoice(
        model_role="app_demo",
        vocabulary="app-demo",
        data_kind="synthetic",
        examples_source="composed",
        role="val",
        manifest_sha256=SOURCE.hashes("app-demo")[0],
        examples_sha256="0" * 64,
        examples=1,
        code_sha="s",
        config=SegmentationConfig(source="validation"),
        scores={},
    )
    path = sg.segmentation_file("app-demo", "synthetic")
    path.write_text(choice.model_dump_json(), encoding="utf-8")
    with pytest.raises(FreezeError, match="phân đoạn app_demo"):
        load_freeze(root, SOURCE)


def test_tolerance_change_and_old_format_are_rejected(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frozen = lock(root)
    with monkeypatch.context() as patch:
        patch.setattr(sm, "TOLERANCE_MS", 500)
        patch.setattr(fz, "_sequence_hashes", lambda _: frozen["sequences"])
        with pytest.raises(FreezeError, match="dung sai"):
            load_freeze(root, SOURCE)
    body = {k: v for k, v in frozen.items() if k != "freeze_id"} | {"format": "signora-freeze-v1"}
    old = json.dumps({"freeze_id": digest(body), **body})
    (root / "freeze.json").write_text(old, encoding="utf-8")
    with pytest.raises(FreezeError, match="định dạng"):
        load_freeze(root, SOURCE)


def test_command_makes_the_recordings_choice_explicit(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for arguments in ([], ["--no-recordings", "--recordings", "a", "--videos", "b"]):
        with pytest.raises(SystemExit):
            fz.main(["--runs-root", str(root), *arguments])
        assert "--no-recordings" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        fz.main(["--runs-root", str(root), "--recordings", "a"])
    assert not (root / "freeze.json").exists()


# --- chấm chuỗi ----------------------------------------------------------------------------


@pytest.fixture
def scorer(root: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Chạy đúng lệnh chấm chuỗi trên nguồn tổng hợp cỡ nhỏ của bộ test."""
    monkeypatch.setattr(ev, "open_source", lambda *_: SOURCE)

    def run(*extra: str) -> int:
        bundle = str(root / RUN / "bundle")
        base = ["--role", "test", "--runs-root", str(root), "--bundle", bundle]
        return ev.main([*base, *extra])

    return run


def _tables(root: Path) -> str:
    return (root / "test" / "tables.md").read_text(encoding="utf-8")


def _sequence_rows(root: Path) -> list[dict[str, str]]:
    with (root / "test" / "sequences.csv").open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.parametrize("sequences_first", [True, False])
def test_final_tables_include_wer_in_either_order(
    root: Path, scorer: Any, sequences_first: bool
) -> None:
    frozen = lock(root)
    if sequences_first:
        assert scorer() == 0
    score_test(SOURCE, root, "sha")
    if not sequences_first:
        assert f"NOT VERIFIED, chưa chấm: {RUN}." in _tables(root)
        assert scorer() == 0
    saved = json.loads(
        (root / "test/sequences/evaluation-subset.svm-seed0.composed.json").read_text("utf-8")
    )
    assert saved["freeze_id"] == frozen["freeze_id"]
    assert saved["examples_sha256"] == frozen["sequences"]["evaluation-subset.test"]
    assert saved["bundle_digest"] == frozen["runs"][0]["bundle_digest"]
    assert saved["tolerance_ms"] == 300 and saved["examples"] == 20
    wer = saved["wer_synthetic"]
    assert wer["reference"] > 0
    text = _tables(root)
    assert "chưa chấm: evaluation-subset" not in text
    assert f"| SVM | tất định, 1 run | {wer['wer']:.4f} |" in text
    assert f"20 chuỗi, {wer['reference']} từ. Dung sai 300 ms" in text
    assert f"NOT VERIFIED: {fz.NO_RECORDINGS}" in text
    rows = _sequence_rows(root)
    assert [row["run"] for row in rows] == [RUN]
    assert float(rows[0]["wer"]) == wer["wer"] and rows[0]["tolerance_ms"] == "300"
    assert json.loads((root / "test/results.json").read_text("utf-8"))["sequences"] == [saved]


def test_result_of_another_freeze_is_never_mixed_in(root: Path, scorer: Any) -> None:
    lock(root)
    scorer()
    path = next((root / "test/sequences").iterdir())
    original = json.loads(path.read_text("utf-8"))
    for change in ({"freeze_id": "x"}, {"bundle_digest": "x"}, {"examples_sha256": "x"}):
        path.write_text(json.dumps(original | change), encoding="utf-8")
        with pytest.raises(FreezeError):
            score_test(SOURCE, root, "sha")


def test_examples_differing_from_the_frozen_file_are_not_saved(
    root: Path, scorer: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Tệp đổi đúng giữa lúc kiểm freeze và lúc đọc ví dụ."""
    lock(root)
    monkeypatch.setattr(ev, "synthetic_examples", lambda *a: (synthetic_examples(*a)[0], "0" * 64))
    with pytest.raises(SystemExit):
        scorer()
    assert "khác bản đã freeze" in capsys.readouterr().err
    assert not (root / "test" / "sequences").exists()


def test_vocabulary_without_frozen_sequences_is_refused_before_reading(
    root: Path, scorer: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    frozen = lock(root)
    del frozen["sequences"]["evaluation-subset.test"]
    monkeypatch.setattr(fz, "load_freeze", lambda *_: frozen)
    with pytest.raises(SystemExit):
        scorer()
    assert "không có chuỗi test đã khoá" in capsys.readouterr().err
    assert not (root / "test-access.jsonl").exists()


def _fake_keypoints(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    clip = make_sequence(1, np.random.default_rng(0))
    fake = types.SimpleNamespace(
        load_model=lambda path: b"",
        extract_video=lambda path, model: None,
        write_cache=lambda path, video, sha: path.write_text(sha),
        read_cache=lambda path, sha: types.SimpleNamespace(arrays=lambda: clip),
    )
    monkeypatch.setattr(ev, "_keypoints", lambda: fake)


def test_recordings_are_scored_only_when_frozen(
    root: Path,
    scorer: Any,
    recorded: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marks, videos = recorded
    _fake_keypoints(monkeypatch)
    monkeypatch.chdir(tmp_path)
    frozen = lock(root, recordings=recorded)
    kept = {k: v for k, v in frozen["recordings"].items() if not k.endswith("sha256")}
    assert kept == {"present": True, "clips": 1, "people": 1, "signs": 1}  # chỉ phần test
    score_test(SOURCE, root, "sha")
    assert "NOT VERIFIED: đã khoá tệp mốc nhưng chưa chấm." in _tables(root)
    arguments = ["--recordings", str(marks), "--videos", str(videos)]
    arguments += ["--cache", str(tmp_path / "cache"), "--model", str(marks)]
    assert scorer(*arguments) == 0
    text = _tables(root)
    assert "Mẫu số: 1 clip của 1 người, 1 động tác. Dung sai 300 ms." in text
    assert "b.mp4" not in text  # chỉ số tổng hợp
    rows = _sequence_rows(root)
    assert (rows[0]["examples_source"], rows[0]["wer"]) == ("self_recorded", "")


@pytest.mark.parametrize("change", ["absent", "marks", "video"])
def test_recordings_added_or_changed_after_freeze_are_refused(
    root: Path,
    scorer: Any,
    recorded: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    change: str,
) -> None:
    marks, videos = recorded
    lock(root, recordings=None if change == "absent" else recorded)
    if change == "marks":
        extra = Annotation(ClipInfo("b.mp4", "p1", "test", "test", "an"))
        extra.add(300, 1650)
        save_annotation(marks, extra)
    if change == "video":
        (videos / "b.mp4").write_bytes(b"quay lai")
    arguments = ["--recordings", str(marks), "--videos", str(videos)]
    with pytest.raises(SystemExit) as stopped:
        scorer(*arguments, "--cache", str(tmp_path / "c"), "--model", str(marks))
    assert stopped.value.code == 2
    expected = {"absent": "Chưa có tệp mốc", "marks": "marks_sha256", "video": "videos_sha256"}
    assert expected[change] in capsys.readouterr().err
    assert not (root / "test-access.jsonl").exists() and not (root / "test").exists()


def test_recordings_without_test_clips_cannot_be_frozen(root: Path, tmp_path: Path) -> None:
    marks = tmp_path / "m.csv"
    save_annotation(marks, Annotation(ClipInfo("a.mp4", "p1", "s", "val", "an")))
    with pytest.raises(FreezeError, match="không có clip nào"):
        lock(root, recordings=(marks, tmp_path))
    assert not (root / "freeze.json").exists()


# --- RAM -----------------------------------------------------------------------------------


def test_peak_ram_sees_memory_released_before_the_end(svm_only: Path) -> None:
    with PeakRam() as ram:
        start = ram.mb
        block = np.ones(120 * 2**17)  # 120 MB, đã chạm vào mọi trang
        ram._stop.wait(0.6)
        del block
    assert start is not None and ram.mb is not None and ram.mb >= start + 100
    record = json.loads((svm_only / RUN / "run.json").read_text("utf-8"))
    assert record["fit"]["peak_ram_mb"] > 50


def test_synthetic_source_is_the_only_one_without_files() -> None:
    assert isinstance(SOURCE, SyntheticSource)
    assert fz._sequence_hashes(FileSource()) != fz._sequence_hashes(SOURCE)
