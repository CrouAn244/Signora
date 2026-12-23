"""Snapshot ảnh minh hoạ đã duyệt: thư mục bất biến, tệp ghim và danh sách thu hồi.

<root>/pin.json                      snapshot đang dùng + sha256 của snapshot.json
<root>/revoked.json                  bộ đã thu hồi; chỉ thêm, dùng chung cho mọi snapshot
<root>/snapshots/<version>/snapshot.json
<root>/snapshots/<version>/images/<sha256>.<đuôi>

Thu hồi nằm ngoài snapshot nên lui về snapshot cũ không bật lại bộ đã thu hồi. Thiếu hoặc hỏng
bất kỳ tệp nào ở trên thì không phục vụ minh hoạ.
"""

import hashlib
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Self
from uuid import uuid4

from pydantic import Field, ValidationError, model_validator

from signora.contracts.sequence import Strict

SHA256 = r"^[0-9a-f]{64}$"
NAME = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MEDIA_TYPES = {"png": "image/png", "jpg": "image/jpeg", "webp": "image/webp"}


class SnapshotError(ValueError):
    pass


class SnapshotStep(Strict):
    step_index: int = Field(ge=1)
    image_sha256: str = Field(pattern=SHA256)
    image_type: str = Field(pattern="^(png|jpg|webp)$")
    description_vi: str = Field(min_length=1, max_length=500)

    @property
    def file_name(self) -> str:
        return f"{self.image_sha256}.{self.image_type}"


class SnapshotSet(Strict):
    entry_id: str = Field(pattern=NAME)
    source_sha256: str = Field(pattern=SHA256)  # clip nguồn: bộ chỉ đúng với clip này
    set_version: str = Field(pattern=NAME)
    steps: list[SnapshotStep] = Field(min_length=1)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if [s.step_index for s in self.steps] != list(range(1, len(self.steps) + 1)):
            raise ValueError("bộ minh hoạ thiếu bước hoặc sai thứ tự")
        return self

    @property
    def set_id(self) -> str:
        return f"{self.entry_id}/{self.set_version}"


class Snapshot(Strict):
    snapshot_version: str = Field(pattern=NAME)
    sets: list[SnapshotSet]

    @model_validator(mode="after")
    def _one_set_per_entry(self) -> Self:
        entries = [s.entry_id for s in self.sets]
        if len(set(entries)) != len(entries):
            raise ValueError("một entry chỉ có một bộ minh hoạ trong snapshot")
        return self


class Pin(Strict):
    snapshot_version: str = Field(pattern=NAME)
    snapshot_sha256: str = Field(pattern=SHA256)


class Revoked(Strict):
    set_ids: list[str]


def image_type(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    raise SnapshotError("ảnh không phải PNG, JPEG hay WebP")


def write_snapshot(root: Path, snapshot: Snapshot, images: Mapping[str, bytes]) -> Pin:
    """Ghi vào thư mục tạm rồi đổi tên: không bao giờ có snapshot dở dang mang tên thật.

    images: sha256 -> nội dung. Snapshot đã tồn tại không bị ghi đè.
    """
    final = root / "snapshots" / snapshot.snapshot_version
    if final.exists():
        raise SnapshotError(f"snapshot {snapshot.snapshot_version} đã có")
    staging = root / "snapshots" / f".tmp-{uuid4().hex}"
    (staging / "images").mkdir(parents=True)
    for step in (step for item in snapshot.sets for step in item.steps):
        data = images.get(step.image_sha256)
        if data is None or hashlib.sha256(data).hexdigest() != step.image_sha256:
            raise SnapshotError("thiếu ảnh hoặc ảnh sai hash")
        if image_type(data) != step.image_type or len(data) > MAX_IMAGE_BYTES:
            raise SnapshotError("ảnh sai định dạng hoặc quá lớn")
        (staging / "images" / step.file_name).write_bytes(data)
    body = snapshot.model_dump_json(indent=1).encode()
    (staging / "snapshot.json").write_bytes(body)
    staging.rename(final)
    if not (root / "revoked.json").exists():
        _replace(root / "revoked.json", Revoked(set_ids=[]).model_dump_json().encode())
    return Pin(
        snapshot_version=snapshot.snapshot_version,
        snapshot_sha256=hashlib.sha256(body).hexdigest(),
    )


def pin_snapshot(root: Path, version: str) -> Pin:
    """Đưa một snapshot có sẵn vào dùng; cũng là cách lui về bản cũ."""
    if not re.match(NAME, version):
        raise SnapshotError("tên snapshot không hợp lệ")
    try:
        body = (root / "snapshots" / version / "snapshot.json").read_bytes()
        found = Snapshot.model_validate_json(body)
    except (OSError, ValidationError) as error:
        raise SnapshotError(f"không đọc được snapshot {version}") from error
    if found.snapshot_version != version:
        raise SnapshotError("snapshot_version không khớp tên thư mục")
    pin = Pin(snapshot_version=version, snapshot_sha256=hashlib.sha256(body).hexdigest())
    _replace(root / "pin.json", pin.model_dump_json().encode())
    return pin


def revoke_sets(root: Path, set_ids: Sequence[str]) -> None:
    path = root / "revoked.json"
    # Tệp hỏng thì dừng: ghi đè sẽ làm mất các lần thu hồi trước.
    current = Revoked.model_validate_json(path.read_bytes()).set_ids if path.exists() else []
    merged = Revoked(set_ids=sorted({*current, *set_ids}))
    _replace(path, merged.model_dump_json().encode())


def read_active(root: Path) -> tuple[Snapshot, Path, frozenset[str]]:
    """Snapshot đang ghim, thư mục ảnh của nó và các bộ đã thu hồi."""
    try:
        pin = Pin.model_validate_json((root / "pin.json").read_bytes())
        revoked = Revoked.model_validate_json((root / "revoked.json").read_bytes())
        directory = root / "snapshots" / pin.snapshot_version
        body = (directory / "snapshot.json").read_bytes()
        if hashlib.sha256(body).hexdigest() != pin.snapshot_sha256:
            raise SnapshotError("snapshot.json không khớp hash đã ghim")
        snapshot = Snapshot.model_validate_json(body)
    except OSError as error:
        raise SnapshotError(f"thiếu tệp snapshot ({type(error).__name__})") from None
    except ValidationError as error:
        raise SnapshotError("tệp snapshot sai định dạng") from error
    return snapshot, directory / "images", frozenset(revoked.set_ids)


def _replace(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    partial.write_bytes(data)
    os.replace(partial, path)
