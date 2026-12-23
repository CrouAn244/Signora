"""Lệnh tái lập và gói bàn giao (SN-012)."""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("sklearn")

from ml.train import handover as ho
from ml.train import run_all as ra
from ml.train.config import DEFAULT_CONFIG, REPO
from ml.train.handover import HandoverError, hand_over
from ml.train.tracking import Tracker, namespace
from signora.bundle import BundleError, load_bundle, read_provenance, write_bundle

RUN = "evaluation-subset/svm-seed0"


def _record(root: Path) -> dict[str, Any]:
    record: dict[str, Any] = json.loads((root / RUN / "run.json").read_text("utf-8"))
    return record


def test_run_and_bundle_record_the_same_command(svm_only: Path) -> None:
    record = _record(svm_only)
    command = record["reproduce_command"]
    assert command.startswith("python -m ml.train.run_all --stage validation")
    provenance = read_provenance(svm_only / RUN / "bundle", record["bundle"]["digest"])
    assert provenance is not None
    for key in ("reproduce_command", "code_sha", "seed", "fingerprint", "config_digest"):
        assert provenance[key] == record[key]


@pytest.mark.parametrize(
    ("vocabulary", "extra", "expected"),
    [
        ("evaluation-447", [], ["evaluation-447"]),
        ("app-demo", ["--cache-root", "E:/bộ đệm"], ["evaluation-subset", "app-demo"]),
        ("app-demo", ["--synthetic", "--device", "cpu"], ["evaluation-subset", "app-demo"]),
    ],
)
def test_recorded_command_repeats_the_original_options(
    monkeypatch: pytest.MonkeyPatch, vocabulary: Any, extra: list[str], expected: list[str]
) -> None:
    """Chạy lại lệnh đã ghi phải gọi run_all với đúng tuỳ chọn cũ, ở thư mục kết quả khác."""
    calls: list[dict[str, Any]] = []

    def fake(source: Any, vocabularies: list[str], **options: Any) -> dict[str, str]:
        calls.append({"kind": source.kind, "vocab": vocabularies, **options})
        return {"x": "done"}

    for name in ("require_gate", "check_segmentation", "warn_power"):
        monkeypatch.setattr(ra, name, lambda *_: None)
    monkeypatch.setattr(ra, "run_all", fake)
    monkeypatch.setattr(ra, "code_sha", lambda: "sha")
    config = REPO / "configs" / "experiment.json"
    base = ["--stage", "validation", "--no-mlflow", "--config", str(config), *extra]
    ra.main([*base, "--vocab", vocabulary])
    first = calls[0]
    command = ra.reproduce_command(vocabulary, first["kind"], first["options"])
    assert command.count('"') == (2 if "E:/bộ đệm" in extra else 0)
    import shlex

    ra.main(shlex.split(command)[3:])
    again = calls[1]
    assert again["vocab"] == expected
    assert again["root"] != first["root"] and "reproduce" in again["root"].as_posix()
    for key in ("kind", "options", "device", "config"):
        assert again[key] == first[key]


def test_custom_config_is_part_of_the_command(tmp_path: Path) -> None:
    other = tmp_path / "x.json"
    shutil.copyfile(DEFAULT_CONFIG, other)
    import argparse

    args = argparse.Namespace(device="cuda", synthetic=True, config=other)
    assert ra._options(args)[-2:] == ["--config", other.resolve().as_posix()]


# --- bàn giao ------------------------------------------------------------------------------


@pytest.fixture
def tracker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Tracker:
    pytest.importorskip("mlflow")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    return Tracker(tmp_path / "mlflow")


NAME = namespace("evaluation-subset", "synthetic")


def test_command_sets_alias_and_exports_only_what_the_api_needs(
    svm_only: Path,
    tmp_path: Path,
    tracker: Tracker,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    record, bundle = _record(svm_only), svm_only / RUN / "bundle"
    version = tracker.log_run(record, [], bundle)["version"]
    run_id = tracker._client.get_model_version(NAME, version).run_id
    logged = tracker._client.get_run(run_id).data.params["reproduce_command"]
    assert logged == record["reproduce_command"]
    monkeypatch.setattr(ho, "connect", lambda: tracker)
    base = ["--vocab", "evaluation-subset", "--synthetic", "--alias", "demo", "--out"]
    first, second = tmp_path / "gói 1", tmp_path / "gói 2"
    assert ho.main([*base, str(first), "--version", version]) == 0
    digest = record["bundle"]["digest"]
    assert digest in capsys.readouterr().out
    assert ho.main([*base, str(second)]) == 0  # alias đã đặt thì không cần --version
    for out in (first, second):
        files = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
        assert files == {
            "handover.json",
            "bundle/bundle.json",
            "bundle/svm.npz",
            "bundle/provenance.json",
        }
        load_bundle(out / "bundle", expected_role="evaluation", expected_digest=digest)
        written = json.loads((out / "handover.json").read_text("utf-8"))
        assert (written["bundle_digest"], written["version"]) == (digest, version)
        assert written["provenance"]["reproduce_command"] == record["reproduce_command"]
    assert not list(tmp_path.glob(".handover-*"))


def test_handover_refuses_and_leaves_alias_alone(
    svm_only: Path, tmp_path: Path, tracker: Tracker
) -> None:
    record, bundle = _record(svm_only), svm_only / RUN / "bundle"
    good = tracker.log_run(record, [], bundle)["version"]
    hand_over(tracker, NAME, "demo", tmp_path / "ok", good)
    manifest = load_bundle(bundle).manifest.model_dump(exclude={"files"})
    bare = tmp_path / "bare"
    write_bundle(bare, manifest, (bundle / "svm.npz").read_bytes())
    without = tracker.log_run(record, [], bare)["version"]
    damaged = tracker.log_run(record, [], bundle)["version"]
    source = Path(tracker._client.get_model_version(NAME, damaged).source.split("///", 1)[1])
    (source / "bundle.json").write_text("{}", encoding="utf-8")
    out = tmp_path / "ra"
    with pytest.raises(HandoverError, match="lệnh tái lập"):
        hand_over(tracker, NAME, "demo", out, without)
    with pytest.raises(BundleError, match="digest"):
        hand_over(tracker, NAME, "demo", out, damaged)
    assert tracker.download(NAME, "demo", tmp_path / "tải").version == good
    with pytest.raises(HandoverError, match="tồn tại"):
        hand_over(tracker, NAME, "demo", tmp_path / "ok", good)
    with pytest.raises(HandoverError, match="repo"):
        hand_over(tracker, NAME, "demo", REPO / "goi-ban-giao", good)
    with pytest.raises(HandoverError, match="alias"):
        hand_over(tracker, NAME, "12", out, good)
    assert not out.exists() and not (REPO / "goi-ban-giao").exists()


def test_extra_file_listed_in_the_bundle_is_not_handed_over(
    svm_only: Path, tmp_path: Path, tracker: Tracker
) -> None:
    """Tệp thừa có khai trong files thì load_bundle nhận, nhưng không được bàn giao."""
    from signora.bundle import bundle_digest
    from signora.bundle.store import sha256_hex

    copy = tmp_path / "bundle"
    shutil.copytree(svm_only / RUN / "bundle", copy)
    (copy / "samples.json").write_text("[]", encoding="utf-8")
    data = json.loads((copy / "bundle.json").read_text("utf-8"))
    data["files"]["samples.json"] = sha256_hex(b"[]")
    (copy / "bundle.json").write_text(json.dumps(data), encoding="utf-8")
    load_bundle(copy, expected_digest=bundle_digest(copy))
    version = tracker.log_run(_record(svm_only), [], copy)["version"]
    with pytest.raises(HandoverError, match=r"samples\.json"):
        hand_over(tracker, NAME, "demo", tmp_path / "ra", version)
