"""Kho duyệt trong bộ nhớ, cùng quy tắc với signora.retrieval.review_store (test đối chiếu)."""

import hashlib
from dataclasses import replace
from pathlib import Path

from ml.illustrations.review import Attempt, Decision, SetRecord


class MemoryStore:
    def __init__(self) -> None:
        self._sets: dict[int, SetRecord] = {}
        self._images: dict[int, tuple[int, Attempt]] = {}
        self._snapshots: dict[str, list[int]] = {}
        self._active: str | None = None

    def sets(self) -> list[SetRecord]:
        return list(self._sets.values())

    def attempts(self, set_id: int) -> list[Attempt]:
        found = [image for owner, image in self._images.values() if owner == set_id]
        return sorted(found, key=lambda a: (a.step_index, a.attempt))

    def add_set(self, entry_id: str, source_sha256: str, version: str, steps: int) -> int:
        set_id = len(self._sets) + 1
        self._sets[set_id] = SetRecord(
            set_id, entry_id, source_sha256, version, steps, False, False
        )
        return set_id

    def add_image(self, set_id: int, step_index: int, staging: Path, name: str) -> int:
        self._open(set_id)
        digest = hashlib.sha256((staging / name).read_bytes()).hexdigest()
        image_id = len(self._images) + 1
        attempt = sum(a.step_index == step_index for a in self.attempts(set_id)) + 1
        image = Attempt(image_id, step_index, attempt, digest, name, "pending", "", None)
        self._images[image_id] = (set_id, image)
        self._sets[set_id] = replace(self._sets[set_id], approved=False)
        return image_id

    def review(self, image_id: int, decision: Decision, reviewer: str, text: str) -> None:
        set_id, image = self._images[image_id]
        self._open(set_id)
        latest = {a.step_index: a for a in self.attempts(set_id)}
        if latest[image.step_index].image_id != image_id:
            raise ValueError("chỉ duyệt lần sinh mới nhất của bước")
        changed = replace(image, status=decision, description_vi=text, reviewer=reviewer)
        self._images[image_id] = (set_id, changed)
        self._sets[set_id] = replace(self._sets[set_id], approved=False)

    def approve_set(self, set_id: int, reviewer: str) -> str:
        self._open(set_id)
        self._sets[set_id] = replace(self._sets[set_id], approved=True)
        return hashlib.sha256(repr(self.attempts(set_id)).encode()).hexdigest()

    def revoke_set(self, set_id: int, reviewer: str, reason: str) -> None:
        self._sets[set_id] = replace(self._sets[set_id], revoked=True)

    def publish(self, staging: Path, version: str, reviewer: str) -> None:
        chosen = [s.set_id for s in self._sets.values() if s.approved and not s.revoked]
        self._snapshots[version] = chosen
        self._active = version

    def pin(self, version: str) -> None:
        self._active = version

    def snapshots(self) -> list[str]:
        return list(reversed(self._snapshots))

    def active(self) -> tuple[str, int] | None:
        if self._active is None:
            return None
        live = [i for i in self._snapshots[self._active] if not self._sets[i].revoked]
        return self._active, len(live)

    def _open(self, set_id: int) -> None:
        if self._sets[set_id].revoked:
            raise ValueError("bộ đã thu hồi")
