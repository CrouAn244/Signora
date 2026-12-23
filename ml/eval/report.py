"""Xuất kết quả test đã chấm thành JSON, CSV và bảng Markdown."""

import csv
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

NAMES = {"svm": "SVM", "gru": "GRU", "tcn": "TCN", "stgcn": "ST-GCN nhỏ"}
TITLES = {
    "evaluation-subset": "Bảng 1. Tập con ứng dụng (SI447, evaluation-subset)",
    "evaluation-447": "Bảng 2. SI447 đầy đủ (evaluation-447)",
}
SEQUENCES = {
    "evaluation-subset": "Tập con ứng dụng (evaluation-subset)",
    "app-demo": "app_demo (không so với evaluation)",
}
TIERS = {"core_si447": "Lõi", "supplemental_low_data": "Bổ sung (ít dữ liệu)"}


def _spread(values: Sequence[float | None], digits: int = 4) -> str:
    """Trung bình ± độ lệch chuẩn mẫu; một run thì chỉ có giá trị đó."""
    present = [v for v in values if v is not None]
    if not present:
        return "không có"
    text = f"{fmean(present):.{digits}f}"
    return text if len(present) == 1 else f"{text} ± {stdev(present):.{digits}f}"


def _table(header: Sequence[str], rows: Iterable[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


def _by_kind(runs: Sequence[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    groups = [(kind, [run for run in runs if run["kind"] == kind]) for kind in NAMES]
    return [(kind, items) for kind, items in groups if items]


def _seeds(kind: str, runs: Sequence[dict[str, Any]]) -> str:
    return "tất định, 1 run" if kind == "svm" else ", ".join(str(run["seed"]) for run in runs)


def _evaluation(vocabulary: str, runs: Sequence[dict[str, Any]]) -> list[str]:
    first = runs[0]["metrics"]
    lines = [
        f"## {TITLES[vocabulary]}",
        "",
        f"Mẫu số: {first['clips']} clip, {first['signers']} người, "
        f"{first['scored_classes']} lớp có mẫu. Clip bị pipeline từ chối tính là sai.",
        "",
    ]
    lines += _table(
        [
            "Phương pháp",
            "Seed",
            "Macro-F1",
            "Top-1",
            "Top-3",
            "Clip hỏng",
            "Train (s)",
            "VRAM đỉnh (MB)",
            "RAM đỉnh (MB)",
        ],
        (
            [
                NAMES[kind],
                _seeds(kind, items),
                _spread([run["metrics"]["macro_f1"] for run in items]),
                _spread([run["metrics"]["top1"] for run in items]),
                _spread([run["metrics"]["top3"] for run in items]),
                items[0]["metrics"]["invalid"],
                _spread([run["fit"]["seconds"] for run in items], 0),
                _spread([run["fit"]["peak_vram_mb"] for run in items], 0),
                _spread([run["fit"].get("peak_ram_mb") for run in items], 0),
            ]
            for kind, items in _by_kind(runs)
        ),
    )
    return [
        *lines,
        "",
        "RAM là phần cả tiến trình train đang giữ, gồm dữ liệu đã nạp.",
        "",
        "Từ chối ngoài vocab tại ngưỡng đã khoá trên validation:",
        "",
        *_rejection(runs),
        *_signers(runs),
    ]


def _signers(runs: Sequence[dict[str, Any]]) -> list[str]:
    """Mọi run của một vocab chấm cùng clip nên số clip, số lớp lấy từ run đầu."""
    groups = _by_kind(runs)
    rows = []
    for i, first in enumerate(runs[0]["per_signer"]):
        cells = [_spread([run["per_signer"][i]["top1"] for run in items]) for _, items in groups]
        rows.append([first["signer"], first["clips"], first["classes"], *cells])
    return [
        "Top-1 theo từng người test (mã người trong manifest):",
        "",
        *_table(["Người", "Clip", "Lớp", *(NAMES[kind] for kind, _ in groups)], rows),
        "",
        "Người có ít clip thì một clip đã làm Top-1 đổi nhiều; đọc cùng cột Clip.",
        "",
    ]


def _rejection(runs: Sequence[dict[str, Any]]) -> list[str]:
    first = runs[0]["rejection"]
    lines = _table(
        ["Phương pháp", "Điểm", "AUROC", "FAR", "Coverage", "Đúng trong phần nhận"],
        (
            [
                NAMES[kind],
                items[0]["score_rule"],
                *(
                    _spread([run["rejection"][name] for run in items])
                    for name in ("auroc", "far", "coverage", "accepted_accuracy")
                ),
            ]
            for kind, items in _by_kind(runs)
        ),
    )
    return [
        *lines,
        "",
        f"Mẫu số: {first['known_clips']} clip trong vocab; {first['unknown_clips']} clip của "
        f"{first['unknown_signers']} người ngoài vocab. Điểm cao nghĩa là thuộc vocab.",
        "",
    ]


def _app(runs: Sequence[dict[str, Any]]) -> list[str]:
    lines = [
        "## Bảng app_demo (không so với hai bảng trên)",
        "",
        "Dữ liệu train và giao thức khác evaluation. Lớp không có test không được gán điểm.",
        "",
    ]
    for run in runs:
        rows = [
            [
                TIERS[tier],
                f"{part['scored_classes']}/{part['classes']}",
                part["clips"],
                part["signers"],
                _spread([part["macro_f1"]]),
                _spread([part["top1"]]),
                _spread([part["top3"]]),
                ", ".join(part["labels_without_test"]) or "không",
            ]
            for tier, part in run["tiers"].items()
        ]
        header = ["Nhóm", "Lớp có test", "Clip", "Người", "Macro-F1", "Top-1", "Top-3"]
        header.append("Lớp không có test")
        lines += [
            f"Bundle `{run['run']}` ({NAMES[run['kind']]}), ngưỡng: {run['threshold_source']}."
        ]
        lines += ["", *_table(header, rows), ""]
    return [*lines, *_rejection(runs), *_signers(runs)]


def _boundaries(rows: Sequence[tuple[str, dict[str, Any]]]) -> list[str]:
    names = ("boundary_f1", "boundary_precision", "boundary_recall", "false_emissions_per_minute")
    counts = ("false_emissions", "over", "under", "missed", "predicted", "truth")
    header = ["Bộ", "F1", "Precision", "Recall", "Đoạn sai/phút", "Đoạn sai", "Cắt thừa"]
    header += ["Gộp thiếu", "Bỏ sót", "Đoạn đoán", "Đoạn thật"]
    return _table(
        header,
        (
            [name, *(_spread([score[key]]) for key in names), *(score[key] for key in counts)]
            for name, score in rows
        ),
    )


def _sequences(output: dict[str, Any]) -> list[str]:
    """WER và ranh giới trên chuỗi ghép. Run đã khoá mà chưa chấm được nêu tên."""
    lines = ["## WER và ranh giới trên chuỗi tổng hợp", ""]
    lines += [
        "Chuỗi ghép từ clip một từ, không đại diện cho ký hiệu liên tục tự nhiên. "
        "Thẻ chưa chắc tính là sai.",
        "",
    ]
    for vocabulary, title in SEQUENCES.items():
        lines += [f"### {title}", ""]
        frozen = [run["run"] for run in output["runs"] if run["vocabulary"] == vocabulary]
        done = [
            item
            for item in output["sequences"]
            if item["vocabulary"] == vocabulary and item["examples_source"] == "composed"
        ]
        waiting = [name for name in frozen if name not in {item["run"] for item in done}]
        if not frozen:
            lines += ["NOT VERIFIED: chưa có run.", ""]
            continue
        if waiting:
            lines += [f"NOT VERIFIED, chưa chấm: {', '.join(waiting)}.", ""]
        if not done:
            continue
        lines += _table(
            ["Phương pháp", "Seed", "WER", "Thay (S)", "Chèn (I)", "Xoá (D)"],
            (
                [
                    NAMES[kind],
                    _seeds(kind, items),
                    _spread([item["wer_synthetic"]["wer"] for item in items]),
                    *(
                        _spread([item["wer_synthetic"][name] for item in items], 1)
                        for name in ("substitutions", "insertions", "deletions")
                    ),
                ]
                for kind, items in _by_kind(done)
            ),
        )
        first = done[0]
        lines += ["", "Ranh giới (mọi run của một vocab dùng chung cấu hình phân đoạn):", ""]
        lines += [*_boundaries([("chuỗi ghép", first["segmentation"])]), ""]
        lines += [
            f"Mẫu số: {first['examples']} chuỗi, {first['wer_synthetic']['reference']} từ. Dung "
            f"sai {first['tolerance_ms']} ms. Cấu hình phân đoạn: {first['config']['source']}. "
            f"Tệp chuỗi: `{first['examples_sha256']}`.",
            "",
        ]
    return [*lines, *_recordings(output)]


def _recordings(output: dict[str, Any]) -> list[str]:
    lines = ["## Ranh giới nghỉ trên video tự quay", ""]
    locked = output["recordings"]
    done = [item for item in output["sequences"] if item["examples_source"] == "self_recorded"]
    if not locked["present"]:
        return [*lines, f"NOT VERIFIED: {locked['note']}", ""]
    if not done:
        return [*lines, "NOT VERIFIED: đã khoá tệp mốc nhưng chưa chấm.", ""]
    return [
        *lines,
        *_boundaries([(f"`{item['run']}`", item["segmentation"]) for item in done]),
        "",
        f"Mẫu số: {locked['clips']} clip của {locked['people']} người, {locked['signs']} động "
        f"tác. Dung sai {done[0]['tolerance_ms']} ms. Không có nhãn ký hiệu nên không có WER. "
        f"Tệp mốc: `{locked['marks_sha256']}`.",
        "",
    ]


def render_markdown(output: dict[str, Any]) -> str:
    lines = ["# Kết quả test nhận diện", ""]
    if output["data_kind"] != "viesign":
        lines += ["**DỮ LIỆU TỔNG HỢP, CHỈ KIỂM MÃ. Không phải kết quả nhận diện.**", ""]
    lines += [
        f"- Freeze: `{output['freeze_id']}`",
        f"- Mã chấm: `{output['scoring_code_sha']}`; "
        f"mã train: {', '.join(sorted({'`' + run['code_sha'] + '`' for run in output['runs']}))}",
        *(
            f"- Manifest {name}: `{known}`; ngoài vocab `{unknown}`"
            for name, (known, unknown) in output["manifests"].items()
        ),
    ]
    lines.append(f"- Run đã khoá: {len(output['runs'])}/{len(output['planned'])} dự kiến")
    if output["missing"]:
        lines.append(f"- Run chưa có: {', '.join(output['missing'])}. {output['missing_reason']}")
    lines.append("")
    for vocabulary in TITLES:
        runs = [run for run in output["runs"] if run["vocabulary"] == vocabulary]
        lines += (
            _evaluation(vocabulary, runs)
            if runs
            else [f"## {TITLES[vocabulary]}", "", "NOT VERIFIED: chưa có run.", ""]
        )
    app = [run for run in output["runs"] if run["vocabulary"] == "app-demo"]
    lines += _app(app) if app else ["## Bảng app_demo", "", "NOT VERIFIED: chưa có run.", ""]
    lines += _sequences(output)
    return "\n".join(lines)


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_reports(output: dict[str, Any], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    text = json.dumps(output, ensure_ascii=False, indent=2) + "\n"
    (directory / "results.json").write_text(text, encoding="utf-8")
    (directory / "tables.md").write_text(render_markdown(output), encoding="utf-8")
    runs = output["runs"]
    common = {"freeze_id": output["freeze_id"], "data_kind": output["data_kind"]}
    _write_csv(
        directory / "summary.csv",
        [
            {
                **common,
                **{k: run[k] for k in ("run", "vocabulary", "kind", "seed", "bundle_digest")},
                "manifest_sha256": output["manifests"][run["vocabulary"]][0],
                "unknown_sha256": output["manifests"][run["vocabulary"]][1],
                **run["metrics"],
                **{f"rejection_{k}": v for k, v in run["rejection"].items()},
                "train_seconds": run["fit"]["seconds"],
                "train_peak_vram_mb": run["fit"]["peak_vram_mb"],
                "train_peak_ram_mb": run["fit"].get("peak_ram_mb"),
            }
            for run in runs
        ],
    )
    for name in ("per_class", "per_signer", "confusion"):
        rows = [{"run": run["run"], **row} for run in runs for row in run[name]]
        _write_csv(directory / f"{name}.csv", rows)
    if output["sequences"]:
        keys = ["run", "vocabulary", "kind", "seed", "bundle_digest", "examples_source"]
        keys += ["examples_sha256", "examples", "tolerance_ms", "scoring_code_sha"]
        wer = ("wer", "substitutions", "insertions", "deletions", "reference")
        _write_csv(
            directory / "sequences.csv",
            [
                {
                    **common,
                    **{key: item[key] for key in keys},
                    **item["segmentation"],
                    **{key: (item.get("wer_synthetic") or {}).get(key) for key in wer},
                }
                for item in output["sequences"]
            ],
        )
