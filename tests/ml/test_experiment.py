"""Chạy thật toàn đường: ma trận validation -> freeze -> chấm test, trên dữ liệu tổng hợp."""

import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml.eval.freeze import FreezeError, freeze, load_freeze
from ml.eval.metrics import INVALID, choose_threshold, classification_report
from ml.train.clips import DataSource, LearningSets, SyntheticSource, TestClips
from ml.train.config import RunSpec, matrix
from ml.train.gate import GateError, require_gate
from ml.train.run_all import run_all, select_app_kind
from ml.train.runs import code_sha, execute_run, read_run, score_clips
from signora.bundle import load_bundle
from signora.contracts.bundle import Vocabulary
from signora.features import FeatureConfig
from tests.ml.conftest import SOURCE, tiny_config

pytest.importorskip("torch")
pytest.importorskip("sklearn")

from ml.eval.score_test import score_test

ALL: tuple[Vocabulary, ...] = ("evaluation-subset", "evaluation-447", "app-demo")


class RealLike(SyntheticSource):
    """Dữ liệu tổng hợp nhưng tự nhận là VieSign, để kiểm cổng."""

    __slots__ = ()

    @property
    def kind(self) -> str:
        return "viesign"


class NoTraining(SyntheticSource):
    """Báo lỗi nếu ai đó đọc dữ liệu học: dùng để chứng minh không train lại."""

    __slots__ = ()

    def learning(self, vocabulary: Vocabulary, features: Sequence[FeatureConfig]) -> LearningSets:
        raise AssertionError("không được đọc lại dữ liệu học")


def like(cls: type[SyntheticSource]) -> SyntheticSource:
    return cls(classes=5, train_per_class=6, eval_per_class=4, unknown_classes=4)


def go(
    root: Path, source: DataSource = SOURCE, vocab: Sequence[Vocabulary] = ALL, **changes: Any
) -> dict[str, str]:
    options: dict[str, Any] = {
        "root": root,
        "config": tiny_config(),
        "sha": "test-sha",
        "device": "cpu",
        "tracker": None,
    } | changes
    return run_all(source, vocab, **options)


@pytest.fixture
def runs(finished: Path, tmp_path: Path) -> Path:
    target = tmp_path / "runs"
    shutil.copytree(finished, target)
    return target


# --- ma trận -------------------------------------------------------------------------------


def test_matrix_covers_every_method_and_seed(finished: Path) -> None:
    config = tiny_config()
    for vocabulary in ALL[:2]:
        specs = matrix(config, vocabulary)
        assert [s.kind for s in specs].count("svm") == 1
        assert {(s.kind, s.seed) for s in specs if s.kind != "svm"} == {
            (kind, seed) for kind in ("gru", "tcn", "stgcn") for seed in (0, 1)
        }
        for spec in specs:
            record = read_run(finished, spec)
            assert record is not None
            manifest = load_bundle(
                finished / spec.name / "bundle",
                expected_role="evaluation",
                expected_digest=record["bundle"]["digest"],
            ).manifest
            assert manifest.vocabulary == vocabulary
            assert manifest.seed == spec.seed
            assert manifest.training_manifest_hash == SOURCE.hashes(vocabulary)[0]
            assert manifest.threshold.source == "validation"
            assert record["val"]["clips"] == record["val_metrics"]["clips"] == 20


def test_validation_metrics_come_from_the_saved_bundle(finished: Path) -> None:
    spec = RunSpec("evaluation-subset", "tcn", 1)
    record = read_run(finished, spec)
    assert record is not None
    recognizer = load_bundle(finished / spec.name / "bundle")
    items = SOURCE._items(2, SOURCE.eval_per_class)
    results = [recognizer.predict(sequence, top_k=1).top_k[0] for sequence, _ in items]
    truth = np.array([label for _, label in items])
    predicted = np.array([r.label_id for r in results])
    report = classification_report(truth, predicted, SOURCE.classes)
    assert record["val_metrics"]["macro_f1"] == pytest.approx(report.macro_f1)
    negatives = SOURCE._items(3, SOURCE.eval_per_class, first=SOURCE.classes, known=False)
    unknown = np.array([recognizer.predict(s, top_k=1).top_k[0].score for s, _ in negatives])
    scores = np.array([r.score for r in results])
    assert record["threshold"]["accept_score"] == pytest.approx(
        choose_threshold(scores, predicted == truth, unknown), abs=1e-5
    )


def test_app_uses_best_subset_architecture_and_final_fit(finished: Path) -> None:
    kind, evidence = select_app_kind(finished, tiny_config())
    means: dict[str, list[float]] = {}
    for item in evidence:
        means.setdefault(item["run"].split("/")[1].split("-seed")[0], []).append(
            item["val_macro_f1"]
        )
    assert np.mean(means[kind]) == max(np.mean(v) for v in means.values())
    record = read_run(finished, RunSpec("app-demo", kind, 0))
    assert record is not None
    assert all(item["run"].startswith("evaluation-subset/") for item in record["selected_from"])
    assert record["refit"]["clips"] == record["train"]["clips"] + 10
    assert record["refit_val"]["clips"] == 10
    # 10 clip dev độc lập < 20: ngưỡng chỉ được ghi là kế thừa
    assert record["threshold"]["source"] == "heuristic"
    bundle = load_bundle(finished / "app-demo" / f"{kind}-seed0" / "bundle")
    assert bundle.manifest.model_role == "app_demo"
    assert bundle.manifest.labels[-1].data_tier == "supplemental_low_data"


@pytest.mark.parametrize("kind", ["svm", "tcn"])
def test_app_threshold_uses_only_dev_clips_the_final_fit_did_not_learn(
    tmp_path: Path, kind: str
) -> None:
    config = tiny_config()
    source = SyntheticSource(classes=5, train_per_class=6, eval_per_class=10, unknown_classes=4)
    record = execute_run(
        RunSpec("app-demo", kind, 0),
        source.learning("app-demo", (config.features("svm"), config.features("gru"))),
        config,
        data_kind="synthetic",
        root=tmp_path,
        sha="s",
        device="cpu",
        tracker=None,
        selected_from=[],
    )
    assert record["threshold"]["source"] == "validation"
    assert record["val"]["clips"] == 50
    assert record["refit"]["clips"] == 30 + 25
    assert record["rejection"]["known_clips"] == record["refit_val"]["clips"] == 25
    final = record["refit"]["fit"]
    if kind == "svm":
        assert (final["C"], final["gamma_scale"]) == (record["fit"]["C"], 0.3)
    else:  # học lại đúng số epoch đã chọn, không dừng sớm theo dev
        assert final["epochs"] == final["best_epoch"] == record["fit"]["best_epoch"]


def test_second_invocation_does_not_train_again(runs: Path) -> None:
    before = {p: p.stat().st_mtime_ns for p in runs.rglob("run.json")}
    status = go(runs, like(NoTraining))
    assert set(status.values()) == {"done"} and len(status) == 15
    assert before == {p: p.stat().st_mtime_ns for p in runs.rglob("run.json")}


def test_interrupted_run_continues_to_the_same_result(finished: Path, runs: Path) -> None:
    spec = RunSpec("evaluation-subset", "gru", 0)
    original = read_run(finished, spec)
    (runs / spec.name / "run.json").unlink()  # tắt máy ngay trước bước cuối
    assert go(runs, vocab=ALL[:1])[spec.name] == "done"
    again = read_run(runs, spec)
    assert original is not None and again is not None
    assert again["bundle"] == original["bundle"]
    assert again["val_metrics"] == original["val_metrics"]


def test_changed_config_is_not_mixed_into_old_results(runs: Path) -> None:
    with pytest.raises(RuntimeError, match="cấu hình"):
        go(runs, config=tiny_config(learning_rate=0.5))


def test_one_failed_run_is_recorded_and_does_not_stop_the_rest(tmp_path: Path) -> None:
    config = tiny_config()
    networks = dict(config.networks)
    networks["gru"] = networks["gru"].model_copy(update={"width": 10**12})
    broken = config.model_copy(update={"networks": networks, "seeds": (0,)})
    status = go(tmp_path, vocab=("evaluation-subset", "app-demo"), config=broken)
    assert status == {
        "evaluation-subset/svm-seed0": "done",
        "evaluation-subset/gru-seed0": "failed",
        "evaluation-subset/tcn-seed0": "done",
        "evaluation-subset/stgcn-seed0": "done",
        "app-demo": "failed",
    }
    assert (tmp_path / "evaluation-subset/gru-seed0/failed.json").is_file()
    assert not (tmp_path / "evaluation-subset/gru-seed0/run.json").exists()


# --- cổng ----------------------------------------------------------------------------------


def test_real_data_needs_a_signed_gate_matching_the_manifests(tmp_path: Path) -> None:
    source, gate = like(RealLike), tmp_path / "GATE_OPEN.json"
    with pytest.raises(GateError, match="chưa mở") as error:
        go(tmp_path / "runs", source, gate=gate)
    assert not gate.exists() and not (tmp_path / "runs").exists()
    template = json.loads(str(error.value).split("nội dung:\n", 1)[1])
    gate.write_text(json.dumps(template), encoding="utf-8")
    with pytest.raises(GateError, match="không hợp lệ"):  # chưa ký tên
        require_gate(source, ALL, gate)
    signed = template | {"approved_by": "An", "approved_at": "2026-12-25T09:00"}
    gate.write_text(json.dumps(signed), encoding="utf-8")
    require_gate(source, ALL, gate)
    signed["manifests"]["evaluation-447"]["sha256"] = "0" * 64
    gate.write_text(json.dumps(signed), encoding="utf-8")
    require_gate(source, ("evaluation-subset",), gate)
    with pytest.raises(GateError, match="evaluation-447"):
        require_gate(source, ALL, gate)


def test_result_folder_never_mixes_synthetic_and_real(runs: Path, tmp_path: Path) -> None:
    source, gate = like(RealLike), tmp_path / "GATE_OPEN.json"
    pairs = {v: dict(zip(("sha256", "unknown_sha256"), source.hashes(v), strict=True)) for v in ALL}
    gate.write_text(
        json.dumps(
            {"gate": "SN-003", "approved_by": "x", "approved_at": "2026-12-25", "manifests": pairs}
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="trộn"):
        go(runs, source, gate=gate)


def test_repository_has_no_gate_file() -> None:
    """Chỉ An tạo tệp này; khi có thật thì nó phải hợp lệ."""
    from ml.train.gate import GATE_FILE, Gate

    if GATE_FILE.exists():
        Gate.model_validate_json(GATE_FILE.read_bytes())


def test_code_sha_is_a_commit() -> None:
    assert len(code_sha().removesuffix("-dirty")) == 40


# --- freeze và test ------------------------------------------------------------------------


class NoTest(SyntheticSource):
    __slots__ = ()

    def test(self, vocabulary: Vocabulary) -> TestClips:
        raise AssertionError("không được đọc test")


def test_scoring_is_refused_before_freeze(runs: Path) -> None:
    with pytest.raises(FreezeError, match="chưa freeze"):
        score_test(like(NoTest), runs, "sha")
    assert not (runs / "test-access.jsonl").exists()


def test_freeze_of_an_empty_folder_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FreezeError, match="chưa có run"):
        freeze(SOURCE, tmp_path, tiny_config())


def test_freeze_lists_missing_runs_and_locks_the_folder(runs: Path) -> None:
    config = tiny_config()
    shutil.rmtree(runs / "evaluation-447" / "stgcn-seed1")
    with pytest.raises(FreezeError, match="stgcn-seed1"):
        freeze(SOURCE, runs, config)
    result = freeze(SOURCE, runs, config, missing_reason="hết giờ máy")
    assert result["missing"] == ["evaluation-447/stgcn-seed1"]
    assert len(result["runs"]) == 14 and len(result["planned"]) == 15
    assert result["seeds"] == {"networks": [0, 1], "svm": [0], "app_demo": [0]}
    roles = {run["vocabulary"]: run["model_role"] for run in result["runs"]}
    assert roles == {
        "evaluation-subset": "evaluation",
        "evaluation-447": "evaluation",
        "app-demo": "app_demo",
    }
    with pytest.raises(FreezeError, match="đã freeze"):
        freeze(SOURCE, runs, config, missing_reason="lần hai")
    with pytest.raises(RuntimeError, match="freeze"):
        go(runs)


@pytest.mark.parametrize("target", ["freeze.json", "run.json", "bundle"])
def test_any_change_after_freeze_blocks_scoring(runs: Path, target: str) -> None:
    freeze(SOURCE, runs, tiny_config())
    run = runs / "evaluation-subset" / "gru-seed0"
    path = {"freeze.json": runs / target, "run.json": run / target}.get(
        target, run / "bundle" / "bundle.json"
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    if target == "freeze.json":
        data["runs"][0]["threshold"]["accept_score"] = 0
    elif target == "run.json":
        data["val_metrics"]["macro_f1"] = 1
    else:
        data["threshold"]["accept_score"] = 0
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises((FreezeError, ValueError)):
        score_test(like(NoTest), runs, "sha")


def test_changed_manifest_after_freeze_is_rejected(runs: Path) -> None:
    freeze(SOURCE, runs, tiny_config())
    other = SyntheticSource(classes=5, train_per_class=6, eval_per_class=3, unknown_classes=4)
    with pytest.raises(FreezeError, match="manifest"):
        load_freeze(runs, other)


def test_final_scoring_reports_every_table(runs: Path) -> None:
    frozen = freeze(SOURCE, runs, tiny_config())
    output = score_test(SOURCE, runs, "score-sha")
    assert {r["run"] for r in output["runs"]} == {r["run"] for r in frozen["runs"]}
    test = SOURCE.test("evaluation-subset")
    run = next(r for r in output["runs"] if r["run"] == "evaluation-subset/svm-seed0")
    recognizer = load_bundle(runs / run["run"] / "bundle")
    predicted = [recognizer.predict(c.sequence, 1).top_k[0].label_id for c in test.known]
    hits = np.mean([p == c.label_id for p, c in zip(predicted, test.known, strict=True)])
    assert run["metrics"]["top1"] == pytest.approx(hits)
    assert run["metrics"]["clips"] == len(test.known) == sum(c["clips"] for c in run["confusion"])
    assert run["rejection"]["unknown_clips"] == len(test.unknown)
    assert run["rejection"]["threshold"] == recognizer.manifest.threshold.accept_score

    app = next(r for r in output["runs"] if r["vocabulary"] == "app-demo")
    extra = app["tiers"]["supplemental_low_data"]
    assert (extra["classes"], extra["scored_classes"]) == (2, 1)
    assert extra["labels_without_test"] == ["tổng hợp 4"]
    assert app["per_class"][4]["f1"] is None and app["per_class"][4]["clips"] == 0
    assert app["tiers"]["core_si447"]["clips"] == 12

    text = (runs / "test" / "tables.md").read_text(encoding="utf-8")
    assert "DỮ LIỆU TỔNG HỢP" in text
    assert frozen["freeze_id"] in text
    for name in ("SVM", "GRU", "TCN", "ST-GCN nhỏ", "Bảng app_demo", "tất định, 1 run", "±"):
        assert name in text
    for name in ("summary.csv", "per_class.csv", "confusion.csv", "results.json"):
        assert (runs / "test" / name).stat().st_size > 0
    # WER và ranh giới chưa chấm phải hiện rõ là chưa có, nêu tên mọi run đã khoá.
    assert output["sequences"] == [] and not (runs / "test" / "sequences.csv").exists()
    section = text.split("## WER và ranh giới", 1)[1]
    waiting = [line for line in section.splitlines() if line.startswith("NOT VERIFIED")]
    assert len(waiting) == 3 and "gru-seed1" in waiting[0] and "app-demo/" in waiting[1]
    assert "- Run đã khoá: 15/15 dự kiến" in text
    assert len((runs / "test-access.jsonl").read_text(encoding="utf-8").splitlines()) == 1


# --- mẫu số --------------------------------------------------------------------------------


def test_invalid_clip_counts_as_wrong_and_rejected() -> None:
    from ml.train.clips import build_clip_set
    from ml.train.synthetic import make_sequence

    good = make_sequence(0, np.random.default_rng(0))
    clips = build_clip_set([(good, 0), (good.slice(0, 3), 1), (good, 1)], [FeatureConfig()])[0]
    assert clips.valid.tolist() == [True, False, True]
    assert clips.invalid_reasons == {"too_short": 1}
    assert clips.valid_labels.tolist() == [0, 1]
    predicted, scores = score_clips(clips, np.array([[2.0, 0.0], [0.0, 1.0]]), "margin")
    assert predicted.tolist() == [0, INVALID, 1]
    assert scores.tolist() == [2, -np.inf, 1]
