"""Cổng dữ liệu SN-003: chỉ An mở, sau khi xem tay. Mã này không bao giờ tạo tệp cổng."""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError

from ml.train.clips import DataSource
from ml.train.config import REPO
from signora.contracts.bundle import Vocabulary
from signora.contracts.sequence import Strict

GATE_FILE = REPO / "manifests" / "GATE_OPEN.json"


class GateError(RuntimeError):
    """Cổng chưa mở, hoặc mở cho manifest khác với manifest đang có."""


class ManifestHashes(Strict):
    sha256: str
    unknown_sha256: str


class Gate(Strict):
    """Chữ ký gắn với hash manifest: đổi manifest thì phải duyệt lại."""

    gate: Literal["SN-003"]
    approved_by: str = Field(min_length=1)
    approved_at: str = Field(min_length=10)
    manifests: dict[Vocabulary, ManifestHashes]


def require_gate(
    source: DataSource, vocabularies: Iterable[Vocabulary], path: Path = GATE_FILE
) -> None:
    """Dữ liệu tổng hợp không cần cổng. Dữ liệu thật thiếu chữ ký khớp hash là lỗi."""
    if source.kind == "synthetic":
        return
    current = {v: ManifestHashes.model_validate(_pair(source.hashes(v))) for v in vocabularies}
    if not path.is_file():
        expected = {name: value.model_dump() for name, value in current.items()}
        template = {"gate": "SN-003", "approved_by": "", "approved_at": "", "manifests": expected}
        raise GateError(
            f"cổng SN-003 chưa mở: thiếu {path}. Sau khi xem tay đạt, An tự tạo tệp này với nội "
            f"dung:\n{json.dumps(template, ensure_ascii=False, indent=2)}"
        )
    try:
        gate = Gate.model_validate_json(path.read_bytes())
    except ValidationError as error:
        raise GateError(f"{path.name} không hợp lệ: {error}") from error
    stale = [name for name, value in current.items() if gate.manifests.get(name) != value]
    if stale:
        raise GateError(f"chữ ký cổng không khớp manifest hiện tại: {stale}")


def _pair(hashes: tuple[str, str]) -> dict[str, str]:
    return {"sha256": hashes[0], "unknown_sha256": hashes[1]}
