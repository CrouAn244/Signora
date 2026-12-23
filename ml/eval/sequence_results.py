"""Kết quả chấm chuỗi (WER, ranh giới) trên test: mỗi run đã freeze một tệp trong test/sequences/.

ml.sequences.evaluate --role test ghi, bảng cuối của ml.eval.score_test đọc. Chạy lệnh nào trước
cũng được: bên chạy sau cập nhật bảng.
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ml.eval.freeze import FreezeError
from ml.eval.report import write_reports
from ml.train.runs import write_json

RESULT_FORMAT = "signora-sequence-result-v1"
COMPOSED, SELF_RECORDED = "composed", "self_recorded"


def frozen_examples_sha256(frozen: Mapping[str, Any], vocabulary: str, source: str) -> str:
    """Hash tệp ví dụ được phép chấm theo freeze."""
    if source == SELF_RECORDED:
        if not frozen["recordings"]["present"]:
            raise FreezeError(f"không chấm video tự quay: {frozen['recordings']['note']}")
        return str(frozen["recordings"]["marks_sha256"])
    name = f"{vocabulary}.test"
    if name not in frozen["sequences"]:
        raise FreezeError(f"không có chuỗi test đã khoá cho {vocabulary}")
    return str(frozen["sequences"][name])


def _folder(root: Path) -> Path:
    return root / "test" / "sequences"


def _path(root: Path, run: str, source: str) -> Path:
    return _folder(root) / f"{run.replace('/', '.')}.{source}.json"


def _check(result: Mapping[str, Any], frozen: Mapping[str, Any], name: str) -> None:
    runs = {run["run"]: run["bundle_digest"] for run in frozen["runs"]}
    if result.get("format") != RESULT_FORMAT or result["freeze_id"] != frozen["freeze_id"]:
        raise FreezeError(f"{name}: kết quả chuỗi thuộc freeze khác")
    if runs.get(result["run"]) != result["bundle_digest"]:
        raise FreezeError(f"{name}: bundle không nằm trong danh sách đã freeze")
    expected = frozen_examples_sha256(frozen, result["vocabulary"], result["examples_source"])
    if result["examples_sha256"] != expected or result["tolerance_ms"] != frozen["tolerance_ms"]:
        raise FreezeError(f"{name}: tệp ví dụ hoặc dung sai khác bản đã freeze")


def load_results(root: Path, frozen: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Mọi kết quả chuỗi đã có, theo thứ tự run; tệp không khớp freeze là lỗi."""
    results = []
    for run in frozen["runs"]:
        for source in (COMPOSED, SELF_RECORDED):
            path = _path(root, run["run"], source)
            if path.is_file():
                result = json.loads(path.read_text(encoding="utf-8"))
                _check(result, frozen, path.name)
                results.append(result)
    return results


def save_result(
    root: Path, frozen: Mapping[str, Any], run: Mapping[str, Any], report: Mapping[str, Any]
) -> Path:
    """Lưu một kết quả rồi viết lại bảng cuối nếu score_test đã chạy."""
    keys = ("run", "vocabulary", "model_role", "kind", "seed", "bundle_digest")
    result = {
        "format": RESULT_FORMAT,
        "freeze_id": frozen["freeze_id"],
        **{key: run[key] for key in keys},
        **report,
    }
    path = _path(root, run["run"], result["examples_source"])
    _check(result, frozen, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, result)
    scored = root / "test" / "results.json"
    if scored.is_file():
        output = json.loads(scored.read_text(encoding="utf-8"))
        if output["freeze_id"] != frozen["freeze_id"]:
            raise FreezeError(f"{scored} thuộc freeze khác; chạy lại ml.eval.score_test")
        write_reports(output | {"sequences": load_results(root, frozen)}, root / "test")
    return path
