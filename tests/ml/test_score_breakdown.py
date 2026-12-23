"""Top-3 và kết quả theo từng người test: chỉ báo cáo thêm, không đổi số đang có."""

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml.eval.metrics import INVALID, classification_report, signer_reports, top_k_hits
from ml.eval.report import write_reports
from ml.eval.score_test import _score_run
from ml.train.clips import TestClip, TestClips
from ml.train.synthetic import make_sequence

CLASSES = 5


def test_top_k_counts_every_rank_and_invalid_clips_as_wrong() -> None:
    truth = np.array([0, 1, 2, 3])
    ranked = np.array([[0, 1, 2], [3, 2, 1], [0, 1, 3], [INVALID] * 3])
    assert top_k_hits(truth, ranked).tolist() == [True, True, False, False]
    # Nhãn thật INVALID (ngoài vocab) không được trùng với ô trống.
    assert not top_k_hits(np.array([INVALID]), np.array([[0, INVALID, INVALID]])).any()
    with pytest.raises(ValueError):
        top_k_hits(truth, ranked[:3])


def test_signer_reports_keep_each_denominator() -> None:
    truth = np.array([0, 0, 1, 2, 2])
    predicted = np.array([0, 1, INVALID, 2, 2])
    rows = signer_reports(truth, predicted, ["10", "10", "10", "2", "37"])
    assert [(r.signer, r.clips, r.classes, r.invalid, r.correct) for r in rows] == [
        ("2", 1, 1, 0, 1),
        ("10", 3, 2, 1, 1),
        ("37", 1, 1, 0, 1),
    ]
    assert rows[1].top1 == pytest.approx(1 / 3)
    overall = classification_report(truth, predicted, 3).top1
    assert sum(r.correct for r in rows) / sum(r.clips for r in rows) == pytest.approx(overall)


@pytest.fixture(scope="module")
def scored(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any], TestClips]:
    """Bundle SVM tổng hợp thật; người "37" chỉ có một clip và clip đó hỏng."""
    pytest.importorskip("sklearn")
    from ml.train.synthetic_bundle import build_synthetic_bundle
    from signora.bundle import bundle_digest

    root = tmp_path_factory.mktemp("breakdown")
    name = "app-demo/svm-seed0"
    build_synthetic_bundle(root / name / "bundle", classes=CLASSES)
    fit = {"seconds": 1.0, "peak_vram_mb": None, "peak_ram_mb": 321.0}
    (root / name / "run.json").write_text(json.dumps({"fit": fit}), encoding="utf-8")
    rng = np.random.default_rng(5)
    # Nhiễu cao để có clip sai Top-1 mà đúng Top-3.
    known = [
        TestClip(make_sequence(i % CLASSES, rng, noise=0.35), i % CLASSES, "10" if i % 3 else "5")
        for i in range(40)
    ]
    known.append(TestClip(make_sequence(0, rng).slice(0, 3), 0, "37"))
    unknown = [TestClip(make_sequence(20 + i, rng), None, "5") for i in range(4)]
    data = TestClips("app-demo", "m" * 64, "u" * 64, known, unknown)
    run = {
        "run": name,
        "vocabulary": "app-demo",
        "kind": "svm",
        "seed": 0,
        "bundle_digest": bundle_digest(root / name / "bundle"),
        "code_sha": "test",
    }
    return root, _score_run(run, root, data), data


def test_run_score_adds_breakdown_without_moving_existing_numbers(
    scored: tuple[Path, dict[str, Any], TestClips],
) -> None:
    from signora.bundle import load_bundle

    root, run, data = scored
    recognizer = load_bundle(root / run["run"] / "bundle")
    truth = np.array([clip.label_id for clip in data.known])
    lists = [
        [c.label_id for c in recognizer.predict(clip.sequence, 3).top_k] for clip in data.known
    ]
    alone = [recognizer.predict(clip.sequence, 1).top_k for clip in data.known]
    top1 = np.array([top[0].label_id if top else INVALID for top in alone])
    expected = classification_report(truth, top1, CLASSES)
    assert {k: run["metrics"][k] for k in expected.summary()} == expected.summary()
    assert run["metrics"]["invalid"] == 1
    hits = np.mean([label in top for label, top in zip(truth, lists, strict=True)])
    assert run["metrics"]["top3"] == pytest.approx(hits)
    assert run["metrics"]["top1"] < run["metrics"]["top3"] < 1

    assert [(r["signer"], r["clips"]) for r in run["per_signer"]] == [
        ("5", 14),
        ("10", 26),
        ("37", 1),
    ]
    assert run["per_signer"][2]["top1"] == 0 and run["per_signer"][2]["invalid"] == 1
    tiers = run["tiers"].values()
    assert sum(t["top3"] * t["clips"] for t in tiers) == pytest.approx(hits * len(truth))


def test_reports_show_top3_and_small_denominators(
    scored: tuple[Path, dict[str, Any], TestClips], tmp_path: Path
) -> None:
    _, run, _ = scored
    evaluation = run | {"vocabulary": "evaluation-subset", "tiers": None}
    output: dict[str, Any] = {
        "data_kind": "synthetic",
        "freeze_id": "f",
        "scoring_code_sha": "s",
        "manifests": {name: ["m", "u"] for name in ("app-demo", "evaluation-subset")},
        "planned": [run["run"], "evaluation-subset/svm-seed0"],
        "recordings": {"present": False, "note": "chưa có"},
        "sequences": [],
        "missing": [],
        "missing_reason": None,
        "runs": [run, evaluation],
    }
    output["manifests"]["app-demo"][1] = "hash-unknown"
    write_reports(output, tmp_path)
    lines = (tmp_path / "tables.md").read_text(encoding="utf-8").splitlines()
    assert sum("| Top-3 |" in line for line in lines) == 2
    assert sum(line == "| 37 | 1 | 1 | 0.0000 |" for line in lines) == 2
    top3 = f"{run['metrics']['top3']:.4f}"
    assert any(line.startswith("| SVM |") and f"| {top3} |" in line for line in lines)
    assert sum("4 clip của 1 người ngoài vocab" in line for line in lines) == 2
    with (tmp_path / "summary.csv").open(encoding="utf-8-sig", newline="") as handle:
        summary = list(csv.DictReader(handle))
    assert [row["unknown_sha256"] for row in summary] == ["hash-unknown", "u"]
    assert [row["rejection_unknown_signers"] for row in summary] == ["1", "1"]
    assert [row["train_peak_ram_mb"] for row in summary] == ["321.0", "321.0"]
    with (tmp_path / "per_signer.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [(r["signer"], r["clips"]) for r in rows[:3]] == [("5", "14"), ("10", "26"), ("37", "1")]
