"""Lỗi ngoài mô hình (MLflow, cache, lỗi tạm thời) không được làm mất hay chặn run đã train."""

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")
pytest.importorskip("sklearn")

from ml.train import run_all as ra
from ml.train import tracking
from ml.train.clips import LearningSets, SyntheticSource
from ml.train.config import RunSpec
from ml.train.runs import execute_run, read_run, run_fingerprint
from ml.train.tracking import TRACKING_FILE, pending_runs, push_pending
from signora.contracts.bundle import Vocabulary
from signora.features import FeatureConfig
from tests.ml.conftest import SOURCE, tiny_config
from tests.ml.test_experiment import ALL, go

CONFIG = tiny_config(max_epochs=2).model_copy(update={"seeds": (0,)})


class DownTracker:
    """MLflow từ chối kết nối, như khi container tắt giữa đêm."""

    def log_run(self, *_: Any) -> dict[str, str]:
        raise ConnectionError("mlflow 5001 refused")


class GoodTracker:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def log_run(self, record: Any, history: Any, bundle_dir: Path) -> dict[str, str]:
        assert (bundle_dir / "bundle.json").is_file()
        assert record["kind"] == "svm" or len(history) == record["fit"]["epochs"]
        self.seen.append(record["run"])
        return {"run_id": f"r{len(self.seen)}", "version": "1"}


# --- MLflow --------------------------------------------------------------------------------


def test_tracker_failure_keeps_every_trained_run_and_can_be_pushed_later(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    vocab: tuple[Vocabulary, ...] = ("evaluation-subset", "app-demo")
    status = go(tmp_path, vocab=vocab, config=CONFIG, tracker=DownTracker())
    assert set(status.values()) == {"done"} and len(status) == 5  # app-demo không bị chặn
    assert "MLflow" in capsys.readouterr().out
    before = {p: p.read_bytes() for p in tmp_path.rglob("run.json")}
    state = json.loads(
        (tmp_path / "evaluation-subset/svm-seed0" / TRACKING_FILE).read_text("utf-8")
    )
    assert state["status"] == "failed" and "refused" in state["error"]
    assert len(pending_runs(tmp_path)) == 5

    good = GoodTracker()
    assert push_pending(good, tmp_path) == (5, 0)
    assert sorted(good.seen) == sorted(status)
    assert pending_runs(tmp_path) == [] and push_pending(good, tmp_path) == (0, 0)
    # run.json đã được freeze theo hash: đẩy bù không được đụng vào.
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("run.json")}


def test_run_all_command_stops_early_when_mlflow_is_unreachable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse() -> None:
        raise ConnectionError("refused")

    monkeypatch.setattr(ra, "connect", refuse)
    arguments = ["--stage", "validation", "--vocab", "evaluation-subset", "--synthetic"]
    arguments += ["--runs-root", str(tmp_path / "r"), "--device", "cpu"]
    with pytest.raises(SystemExit) as stopped:
        ra.main(arguments)
    assert stopped.value.code == 2 and "--no-mlflow" in capsys.readouterr().err
    assert not (tmp_path / "r").exists()


def test_connect_detects_a_dead_server(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:9")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    with pytest.raises(Exception, match=r"127\.0\.0\.1"):
        tracking.connect()


# --- cache và lỗi từng vocab ---------------------------------------------------------------


class Broken(SyntheticSource):
    """Vocab 447 thiếu cache; order ghi lại thứ tự kiểm và đọc."""

    __slots__ = ()
    order: list[str] = []  # noqa: RUF012

    def check(self, vocabulary: Vocabulary) -> None:
        self.order.append(f"check {vocabulary}")
        if vocabulary == "evaluation-447":
            raise FileNotFoundError("thiếu cache keypoint của 1/4261 clip")

    def learning(self, vocabulary: Vocabulary, features: Sequence[FeatureConfig]) -> LearningSets:
        self.order.append(f"learn {vocabulary}")
        return SyntheticSource.learning(self, vocabulary, features)


def _like(cls: type[SyntheticSource]) -> SyntheticSource:
    return cls(**dataclasses.asdict(SOURCE))


def test_every_cache_is_checked_before_training_and_one_bad_vocabulary_fails_alone(
    tmp_path: Path,
) -> None:
    source = _like(Broken)
    Broken.order.clear()
    status = go(tmp_path, source, config=CONFIG)
    assert status.pop("evaluation-447") == "failed"
    assert set(status.values()) == {"done"} and "app-demo/" in " ".join(status)
    assert Broken.order[:3] == [f"check {v}" for v in ALL]
    assert "learn evaluation-447" not in Broken.order
    failed = tmp_path / "evaluation-447" / "failed.json"
    assert "4261" in json.loads(failed.read_text("utf-8"))["error"]
    status = go(tmp_path, config=CONFIG)  # có đủ cache rồi thì chạy tiếp cùng lệnh
    assert set(status.values()) == {"done"} and not failed.exists()


class BreaksWhileReading(SyntheticSource):
    __slots__ = ()

    def learning(self, vocabulary: Vocabulary, features: Sequence[FeatureConfig]) -> LearningSets:
        if vocabulary == "evaluation-subset":
            raise ValueError("cache hỏng")
        return SyntheticSource.learning(self, vocabulary, features)


def test_error_while_reading_does_not_stop_the_other_vocabulary(tmp_path: Path) -> None:
    status = go(tmp_path, _like(BreaksWhileReading), config=CONFIG)
    assert status["evaluation-subset"] == status["app-demo"] == "failed"
    assert status["evaluation-447/tcn-seed0"] == "done"


# --- thử lại -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "failures", "calls", "expected"),
    [
        (RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"), 1, 2, "done"),
        (RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"), 9, 2, "failed"),
        (PermissionError("tệp đang bị phần mềm khác giữ"), 1, 2, "done"),
        (ValueError("checkpoint thuộc cấu hình khác"), 9, 1, "failed"),
        (FileNotFoundError("không có tệp"), 9, 1, "failed"),
        (FloatingPointError("loss không hữu hạn"), 9, 1, "failed"),
    ],
)
def test_only_possibly_transient_errors_are_retried_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    failures: int,
    calls: int,
    expected: str,
) -> None:
    seen: list[str] = []
    real = execute_run

    def flaky(spec: RunSpec, *args: Any, **options: Any) -> dict[str, Any]:
        if spec.kind == "tcn":
            seen.append(spec.name)
            if len(seen) <= failures:
                raise error
        return real(spec, *args, **options)

    monkeypatch.setattr(ra, "execute_run", flaky)
    status = go(tmp_path, vocab=("evaluation-subset",), config=CONFIG)
    assert status["evaluation-subset/tcn-seed0"] == expected and len(seen) == calls
    failed = tmp_path / "evaluation-subset/tcn-seed0/failed.json"
    assert failed.exists() == (expected == "failed")
    if expected == "failed":
        assert json.loads(failed.read_text("utf-8"))["attempts"] == calls


# --- nguồn gốc mã và nguồn điện ------------------------------------------------------------


def test_resuming_with_other_code_is_warned_and_recorded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = RunSpec("evaluation-subset", "gru", 0)
    go(tmp_path, vocab=ALL[:1], config=CONFIG, sha="aaa")
    capsys.readouterr()
    (tmp_path / spec.name / "run.json").unlink()  # tắt máy sau khi học xong, rồi đổi mã
    go(tmp_path, vocab=ALL[:1], config=CONFIG, sha="bbb")
    assert "aaa" in capsys.readouterr().out
    record = read_run(tmp_path, spec)
    assert record is not None and record["fit"]["code_shas"] == ["aaa", "bbb"]
    same = read_run(tmp_path, RunSpec("evaluation-subset", "tcn", 0))
    assert same is not None and same["fit"]["code_shas"] == ["aaa"]


def test_extractor_version_is_part_of_the_fingerprint(monkeypatch: pytest.MonkeyPatch) -> None:
    from ml.train import runs

    arguments = (RunSpec("evaluation-subset", "gru", 0), CONFIG, "synthetic", ("a", "b"))
    before = run_fingerprint(*arguments)
    monkeypatch.setattr(runs, "EXTRACTOR_VERSION", "mediapipe-khác")
    assert run_fingerprint(*arguments) != before


def test_battery_power_is_warned_at_start(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert ra.on_battery() in (True, False, None)
    for state, warned in ((True, True), (False, False), (None, False)):
        monkeypatch.setattr(ra, "on_battery", lambda state=state: state)
        ra.warn_power()
        assert ("sạc" in capsys.readouterr().out) == warned
