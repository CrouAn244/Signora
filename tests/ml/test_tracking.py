from pathlib import Path

import pytest

from ml.train.config import RunSpec
from ml.train.runs import read_run
from ml.train.tracking import Tracker, namespace
from signora.bundle import BundleError, bundle_digest
from tests.ml.conftest import SOURCE

mlflow = pytest.importorskip("mlflow")


@pytest.fixture
def tracker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Tracker:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    return Tracker(tmp_path / "mlflow")


def test_run_is_logged_and_bundle_reloads_from_registry(
    finished: Path, tmp_path: Path, tracker: Tracker
) -> None:
    spec = RunSpec("evaluation-subset", "gru", 1)
    record = read_run(finished, spec)
    assert record is not None
    bundle = finished / spec.name / "bundle"
    history = [{"epoch": 1.0, "train_loss": 2.0}, {"epoch": 2.0, "train_loss": 1.0}]
    logged = tracker.log_run(record, history, bundle)
    run = tracker._client.get_run(logged["run_id"])
    assert run.data.params["seed"] == "1"
    assert run.data.params["manifest_sha256"] == SOURCE.hashes("evaluation-subset")[0]
    assert run.data.params["val.clips"] == "20"
    assert run.data.tags["code_sha"] == "test-sha"
    assert run.data.metrics["val_metrics.macro_f1"] == record["val_metrics"]["macro_f1"]
    points = tracker._client.get_metric_history(logged["run_id"], "epoch.train_loss")
    assert [(p.step, p.value) for p in points] == [(1, 2.0), (2, 1.0)]

    name = namespace("evaluation-subset", "synthetic")
    tracker.set_alias(name, "candidate", logged["version"])
    for i, key in enumerate((logged["version"], "candidate")):
        loaded = tracker.load(name, key, tmp_path / f"tải {i}")
        assert loaded.manifest.bundle_version == record["bundle"]["version"]
    sequence = SOURCE._items(2, 1)[0][0]
    from signora.bundle import load_bundle

    assert loaded.predict(sequence).top_k == load_bundle(bundle).predict(sequence).top_k
    assert not list((tmp_path / "mlflow").rglob("mlruns"))


def test_namespaces_are_separate_and_wrong_vocabulary_is_rejected(
    finished: Path, tracker: Tracker
) -> None:
    names = {
        namespace(v, k)
        for v in ("evaluation-subset", "evaluation-447", "app-demo")
        for k in ("viesign", "synthetic")
    }
    assert len(names) == 6
    record = read_run(finished, RunSpec("evaluation-subset", "svm", 0))
    assert record is not None
    with pytest.raises(ValueError, match="namespace"):
        tracker.log_run(record, [], finished / "evaluation-447" / "svm-seed0" / "bundle")


def test_tampered_artifact_is_rejected_on_load(
    finished: Path, tmp_path: Path, tracker: Tracker
) -> None:
    spec = RunSpec("evaluation-subset", "svm", 0)
    record = read_run(finished, spec)
    assert record is not None
    bundle = finished / spec.name / "bundle"
    version = tracker.log_run(record, [], bundle)["version"]
    stored = next((tmp_path / "mlflow" / "artifacts").rglob("bundle.json"))
    stored.write_text(stored.read_text(encoding="utf-8") + " ", encoding="utf-8")
    assert bundle_digest(stored.parent) != record["bundle"]["digest"]
    with pytest.raises(BundleError, match="digest"):
        tracker.load(namespace("evaluation-subset", "synthetic"), version, tmp_path / "tải")
