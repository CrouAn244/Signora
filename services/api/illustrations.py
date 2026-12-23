"""Ảnh minh hoạ cho API: chỉ bộ nguyên vẹn, đã duyệt, chưa thu hồi trong snapshot đang ghim."""

import hashlib
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from signora.contracts.lookup import IllustrationSet, IllustrationStep
from signora.retrieval.catalog import Clip
from signora.retrieval.snapshot import (
    MEDIA_TYPES,
    SnapshotError,
    SnapshotSet,
    SnapshotStep,
    read_active,
)

# Lookup hỏi hàng trăm clip mỗi lượt nên dùng lại trạng thái trong 1 giây; route ảnh luôn đọc mới.
_LOOKUP_MAX_AGE_S = 1.0


@dataclass(frozen=True, slots=True)
class _Active:
    checked_at: float = float("-inf")
    version: str | None = None
    problem: str | None = "chưa cấu hình thư mục minh hoạ"
    images: Path = Path()
    sets: Mapping[str, SnapshotSet] = field(default_factory=dict)


class IllustrationLibrary:
    def __init__(self, root: Path | None, clips: Mapping[str, Clip]) -> None:
        self._root = root
        self._clips = clips
        self._active = _Active()
        self._verified: dict[str, tuple[int, int]] = {}  # tên ảnh -> (mtime_ns, size) đã kiểm hash
        self._lock = threading.Lock()

    @property
    def status(self) -> tuple[str | None, str | None]:
        """(snapshot đang phục vụ, lý do không phục vụ)."""
        active = self._current(0)
        return active.version, active.problem

    def for_clip(self, clip: Clip) -> IllustrationSet | None:
        found = self._current(_LOOKUP_MAX_AGE_S).sets.get(clip.entry_id)
        if found is None or not self._intact(found):
            return None
        base = f"/v1/illustrations/{found.entry_id}/{found.set_version}"
        return IllustrationSet(
            illustration_set_version=found.set_version,
            steps=[
                IllustrationStep(
                    step_index=step.step_index,
                    step_count=len(found.steps),
                    description_vi=step.description_vi,
                    image_url=f"{base}/{step.step_index}",
                )
                for step in found.steps
            ],
        )

    def image(self, entry_id: str, set_version: str, step_index: int) -> tuple[bytes, str] | None:
        found = self._current(0).sets.get(entry_id)
        if found is None or found.set_version != set_version or not self._intact(found):
            return None
        for step in found.steps:
            if step.step_index == step_index:
                data = self._read(step)
                return None if data is None else (data, MEDIA_TYPES[step.image_type])
        return None

    def _current(self, max_age_s: float) -> _Active:
        now = time.monotonic()
        with self._lock:
            if self._root is None or now - self._active.checked_at < max_age_s:
                return self._active
            try:
                snapshot, images, revoked = read_active(self._root)
            except SnapshotError as error:
                self._active = _Active(checked_at=now, problem=str(error))
                return self._active
            if images != self._active.images:
                self._verified.clear()
            self._active = _Active(
                checked_at=now,
                version=snapshot.snapshot_version,
                problem=None,
                images=images,
                sets={
                    item.entry_id: item
                    for item in snapshot.sets
                    if item.set_id not in revoked and self._same_clip(item)
                },
            )
            return self._active

    def _same_clip(self, item: SnapshotSet) -> bool:
        clip = self._clips.get(item.entry_id)
        return clip is not None and clip.sha256 == item.source_sha256

    def _intact(self, item: SnapshotSet) -> bool:
        return all(self._checked(step) for step in item.steps)

    def _checked(self, step: SnapshotStep) -> bool:
        try:
            info = (self._active.images / step.file_name).stat(follow_symlinks=False)
        except OSError:
            return False
        signature = (info.st_mtime_ns, info.st_size)
        if self._verified.get(step.file_name) == signature:
            return True
        if self._read(step) is None:
            return False
        self._verified[step.file_name] = signature
        return True

    def _read(self, step: SnapshotStep) -> bytes | None:
        path = self._active.images / step.file_name
        try:
            data = None if path.is_symlink() else path.read_bytes()
        except OSError:
            return None
        if data is None or hashlib.sha256(data).hexdigest() != step.image_sha256:
            return None
        return data
