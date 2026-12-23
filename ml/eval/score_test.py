"""Chấm test cuối trên đúng các bundle đã freeze, rồi xuất bảng.

python -m ml.eval.score_test [--runs-root ...] [--synthetic]

Mỗi lần chạy ghi thêm một dòng vào test-access.jsonl. Kết quả ở <runs-root>/test/. WER và ranh giới
do ml.sequences.evaluate --role test chấm riêng; bảng ghi NOT VERIFIED cho tới khi có.
"""

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ml.eval.freeze import FreezeError, add_source_arguments, load_freeze, resolve_source
from ml.eval.metrics import (
    INVALID,
    ClassificationReport,
    classification_report,
    rejection_report,
    signer_reports,
    top_k_hits,
)
from ml.eval.report import write_reports
from ml.eval.sequence_results import load_results
from ml.train.clips import DataSource, TestClip, TestClips
from ml.train.gate import GATE_FILE, GateError, require_gate
from ml.train.runs import RUN_FILE, code_sha
from signora.bundle import BundleRecognizer, load_bundle
from signora.contracts.bundle import Label

TOP_K = 3


def _predict(
    recognizer: BundleRecognizer, clips: Sequence[TestClip]
) -> tuple[NDArray[np.int64], NDArray[np.float64], dict[str, int]]:
    """[N, TOP_K] nhãn xếp hạng và [N] điểm top-1, đi đúng đường predict() của API.

    Clip bị từ chối đầu vào có mọi nhãn INVALID và điểm -inf."""
    ranked = np.full((len(clips), TOP_K), INVALID, dtype=np.int64)
    scores = np.full(len(clips), -np.inf)
    reasons: Counter[str] = Counter()
    for i, clip in enumerate(clips):
        result = recognizer.predict(clip.sequence, top_k=TOP_K)
        if result.top_k:
            ranked[i, : len(result.top_k)] = [c.label_id for c in result.top_k]
            scores[i] = result.top_k[0].score
        else:
            reasons[result.reason or ""] += 1
    return ranked, scores, dict(reasons)


def _tiers(
    report: ClassificationReport,
    labels: Sequence[Label],
    truth: NDArray[np.int64],
    ranked: NDArray[np.int64],
    clips: Sequence[TestClip],
) -> dict[str, Any]:
    """App: tách lõi và bổ sung. F1 từng lớp tính trên toàn bộ từ vựng app; lớp không có test bị
    loại khỏi trung bình và liệt kê riêng, không gán điểm."""
    top1, top3 = truth == ranked[:, 0], top_k_hits(truth, ranked)
    result = {}
    for tier in ("core_si447", "supplemental_low_data"):
        ids = np.array([label.label_id for label in labels if label.data_tier == tier])
        tested = ids[report.support[ids] > 0]
        inside = np.isin(truth, ids)
        result[tier] = {
            "classes": len(ids),
            "scored_classes": len(tested),
            "clips": int(inside.sum()),
            "signers": len({clip.signer for clip, use in zip(clips, inside, strict=True) if use}),
            "macro_f1": float(report.f1[tested].mean()) if len(tested) else None,
            "top1": float(top1[inside].mean()) if inside.any() else None,
            "top3": float(top3[inside].mean()) if inside.any() else None,
            "labels_without_test": [
                labels[i].label_vi for i in ids.tolist() if report.support[i] == 0
            ],
        }
    return result


def _score_run(run: dict[str, Any], root: Path, data: TestClips) -> dict[str, Any]:
    recognizer = load_bundle(root / run["run"] / "bundle", expected_digest=run["bundle_digest"])
    labels = recognizer.manifest.labels
    truth = np.array([clip.label_id for clip in data.known], dtype=np.int64)
    ranked, scores, reasons = _predict(recognizer, data.known)
    predicted = ranked[:, 0]
    _, negative, _ = _predict(recognizer, data.unknown)
    report = classification_report(truth, predicted, len(labels))
    rejection = rejection_report(
        scores, predicted == truth, negative, recognizer.manifest.threshold.accept_score
    )
    people = {
        label.label_id: len({c.signer for c in data.known if c.label_id == label.label_id})
        for label in labels
    }
    rows, columns = np.nonzero(report.confusion)
    record = json.loads((root / run["run"] / RUN_FILE).read_text(encoding="utf-8"))
    return {
        **{key: run[key] for key in ("run", "vocabulary", "kind", "seed", "bundle_digest")},
        "score_rule": recognizer.manifest.threshold.score_rule,
        "threshold_source": recognizer.manifest.threshold.source,
        "code_sha": run["code_sha"],
        "metrics": report.summary()
        | {
            "top3": float(top_k_hits(truth, ranked).mean()),
            "signers": len({clip.signer for clip in data.known}),
        },
        "invalid_reasons": reasons,
        "rejection": asdict(rejection)
        | {"unknown_signers": len({clip.signer for clip in data.unknown})},
        "tiers": _tiers(report, labels, truth, ranked, data.known)
        if run["vocabulary"] == "app-demo"
        else None,
        "fit": record["fit"],
        "per_class": [
            {
                "label_id": label.label_id,
                "label_vi": label.label_vi,
                "data_tier": label.data_tier,
                "clips": int(report.support[label.label_id]),
                "signers": people[label.label_id],
                "precision": _value(report.precision[label.label_id]),
                "recall": _value(report.recall[label.label_id]),
                "f1": _value(report.f1[label.label_id]),
            }
            for label in labels
        ],
        "per_signer": [
            asdict(row) for row in signer_reports(truth, predicted, [c.signer for c in data.known])
        ],
        "confusion": [
            {
                "true": labels[r].label_vi,
                "predicted": labels[c].label_vi if c < len(labels) else None,  # None: clip hỏng
                "clips": int(report.confusion[r, c]),
            }
            for r, c in zip(rows.tolist(), columns.tolist(), strict=True)
        ],
    }


def _value(x: float) -> float | None:
    return None if np.isnan(x) else float(x)


def score_test(source: DataSource, root: Path, sha: str, gate: Path = GATE_FILE) -> dict[str, Any]:
    frozen = load_freeze(root, source)
    vocabularies = sorted({run["vocabulary"] for run in frozen["runs"]})
    require_gate(source, vocabularies, gate)
    with (root / "test-access.jsonl").open("a", encoding="utf-8") as log:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        log.write(json.dumps({"at": now, "freeze_id": frozen["freeze_id"], "code_sha": sha}) + "\n")
    results = []
    for vocabulary in vocabularies:
        data = source.test(vocabulary)
        if [data.manifest_sha256, data.unknown_sha256] != frozen["manifests"][vocabulary]:
            raise RuntimeError(f"tập test {vocabulary} không thuộc manifest đã freeze")
        for run in frozen["runs"]:
            if run["vocabulary"] == vocabulary:
                results.append(_score_run(run, root, data))
                print(f"{run['run']}: đã chấm {len(data.known)} clip", flush=True)
    output = {
        "data_kind": frozen["data_kind"],
        "freeze_id": frozen["freeze_id"],
        "scored_at": now,
        "scoring_code_sha": sha,
        "manifests": frozen["manifests"],
        "planned": frozen["planned"],
        "recordings": frozen["recordings"],
        "missing": frozen["missing"],
        "missing_reason": frozen["missing_reason"],
        "runs": results,
        "sequences": load_results(root, frozen),
    }
    write_reports(output, root / "test")
    return output


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_arguments(parser)
    args = parser.parse_args(argv)
    source, root = resolve_source(args)
    try:
        score_test(source, root, code_sha())
    except (GateError, FreezeError) as error:
        parser.exit(2, f"{error}\n")
    print(f"bảng ở {root / 'test'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
