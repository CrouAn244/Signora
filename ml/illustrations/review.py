"""Duyệt ảnh AI (S37/S38): quy tắc nằm ở đây, giao diện chỉ hiển thị, hồ sơ ở PostgreSQL.

Bảng và snapshot do signora.retrieval.review_store / snapshot quản lý. Module này thêm những điều
kho đó không biết: checklist, khung tham chiếu còn hiệu lực, hàng đợi sinh lại và số liệu duyệt.
"""

import hashlib
import importlib
import json
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol

import psycopg

from ml.illustrations.jobs import JobQueue
from ml.illustrations.refs import RefSet

DEFAULT_SNAPSHOTS = Path("D:/signora-derived/illustration-snapshots")
MAX_DESCRIPTION = 500  # trần của snapshot

Decision = Literal["approved", "wrong", "regenerate"]
CHECKLIST = {
    "hand_shape": "Đúng hình bàn tay và từng ngón",
    "palm": "Đúng hướng lòng bàn tay và hướng ngón",
    "side": "Đúng tay trái / tay phải, ảnh không bị lật",
    "place": "Đúng vị trí tay so với mặt và thân",
    "face": "Đúng biểu cảm: miệng, mắt, mũi, lông mày",
    "order": "Đúng thứ tự bước và pha chuyển động",
    "text": "Mô tả tiếng Việt khớp với động tác",
    "identity": "Không nhận ra người thật; không chữ, biển tên",
}


class DeskError(ValueError):
    """Thao tác duyệt không hợp lệ; thông báo hiện thẳng cho người duyệt."""


@dataclass(frozen=True, slots=True)
class SetRecord:
    set_id: int
    entry_id: str
    source_sha256: str
    set_version: str
    step_count: int
    approved: bool
    revoked: bool


@dataclass(frozen=True, slots=True)
class Attempt:
    image_id: int
    step_index: int
    attempt: int
    image_sha256: str
    staging_name: str
    status: str  # pending | approved | wrong | regenerate
    description_vi: str
    reviewer: str | None


class ReviewStore(Protocol):
    def sets(self) -> list[SetRecord]: ...

    def attempts(self, set_id: int) -> list[Attempt]:
        """Mọi lần sinh, theo bước rồi theo lần."""
        ...

    def add_set(self, entry_id: str, source_sha256: str, version: str, steps: int) -> int: ...

    def add_image(self, set_id: int, step_index: int, staging: Path, name: str) -> int: ...

    def review(self, image_id: int, decision: Decision, reviewer: str, text: str) -> None: ...

    def approve_set(self, set_id: int, reviewer: str) -> str: ...

    def revoke_set(self, set_id: int, reviewer: str, reason: str) -> None: ...

    def publish(self, staging: Path, version: str, reviewer: str) -> None:
        """Tạo snapshot từ các bộ đã duyệt và đưa vào phục vụ."""
        ...

    def pin(self, version: str) -> None: ...

    def snapshots(self) -> list[str]:
        """Mới nhất trước."""
        ...

    def active(self) -> tuple[str, int] | None:
        """(snapshot đang phục vụ, số bộ còn phục vụ được)."""
        ...


class PostgresStore:
    """Nối vào signora.retrieval của SN-021. Nạp động vì gói đó có thể chưa có ở nhánh đang chạy."""

    def __init__(self, conn: psycopg.Connection[Any], snapshot_root: Path) -> None:
        self._conn, self._root = conn, snapshot_root
        self._store: Any = importlib.import_module("signora.retrieval.review_store")
        self._snapshot: Any = importlib.import_module("signora.retrieval.snapshot")

    def sets(self) -> list[SetRecord]:
        rows = self._conn.execute(
            "SELECT set_pk, entry_id, source_sha256, set_version, step_count,"
            " approved_digest IS NOT NULL, revoked_at IS NOT NULL"
            " FROM illustration_sets ORDER BY set_pk"
        )
        return [SetRecord(*row) for row in rows]

    def attempts(self, set_id: int) -> list[Attempt]:
        rows = self._conn.execute(
            "SELECT image_pk, step_index, attempt, image_sha256, staging_name, status,"
            " description_vi, reviewer FROM illustration_images WHERE set_pk = %s"
            " ORDER BY step_index, attempt",
            (set_id,),
        )
        return [Attempt(*row) for row in rows]

    def add_set(self, entry_id: str, source_sha256: str, version: str, steps: int) -> int:
        return int(self._store.add_set(self._conn, entry_id, source_sha256, version, steps))

    def add_image(self, set_id: int, step_index: int, staging: Path, name: str) -> int:
        return int(self._store.add_image(self._conn, set_id, step_index, staging, name))

    def review(self, image_id: int, decision: Decision, reviewer: str, text: str) -> None:
        self._store.review_image(self._conn, image_id, decision, reviewer, text)

    def approve_set(self, set_id: int, reviewer: str) -> str:
        return str(self._store.approve_set(self._conn, set_id, reviewer))

    def revoke_set(self, set_id: int, reviewer: str, reason: str) -> None:
        self._store.revoke_set(self._conn, set_id, self._root, reviewer, reason)

    def publish(self, staging: Path, version: str, reviewer: str) -> None:
        self._store.publish_snapshot(self._conn, self._root, staging, version, reviewer)
        self._snapshot.pin_snapshot(self._root, version)

    def pin(self, version: str) -> None:
        self._snapshot.pin_snapshot(self._root, version)

    def snapshots(self) -> list[str]:
        rows = self._conn.execute(
            "SELECT snapshot_version FROM illustration_snapshots ORDER BY created_at DESC"
        )
        return [str(row[0]) for row in rows]

    def active(self) -> tuple[str, int] | None:
        try:
            snapshot, _, revoked = self._snapshot.read_active(self._root)
        except self._snapshot.SnapshotError:
            return None
        return snapshot.snapshot_version, sum(s.set_id not in revoked for s in snapshot.sets)


@dataclass(frozen=True, slots=True)
class DeskSet:
    record: SetRecord
    ref: RefSet | None  # None: khung ở staging không còn hoặc đã được thay bằng bản khác
    attempts: tuple[Attempt, ...]

    def history(self, step_index: int) -> list[Attempt]:
        return [a for a in self.attempts if a.step_index == step_index]

    @property
    def latest(self) -> dict[int, Attempt]:
        return {a.step_index: a for a in self.attempts}

    @property
    def state(self) -> str:
        """revoked | approved | ready (đủ ảnh đạt) | review | waiting (chờ sinh ảnh)."""
        if self.record.revoked:
            return "revoked"
        if self.record.approved:
            return "approved"
        statuses = [a.status for a in self.latest.values()]
        if "pending" in statuses:
            return "review"
        if len(statuses) == self.record.step_count and set(statuses) == {"approved"}:
            return "ready"
        return "waiting"


class ReviewDesk:
    def __init__(self, store: ReviewStore, queue: JobQueue) -> None:
        self.store, self.queue = store, queue
        self._log = queue.root / "review-log.jsonl"

    def sync(self) -> int:
        """Đưa ảnh mới nhận ở hàng đợi vào hồ sơ duyệt; chạy lại không thêm trùng."""
        refs = {(r.entry_id, r.set_version): r for r in self.queue.refs.all()}
        records = {(r.entry_id, r.set_version): r for r in self.store.sets()}
        ids = {key: record.set_id for key, record in records.items()}
        known = {a.staging_name for set_id in ids.values() for a in self.store.attempts(set_id)}
        added = 0
        for job in self.queue.jobs("received"):
            key = (job.entry_id, job.set_version)
            assert job.result_name is not None
            if job.result_name in known or key not in refs:
                continue
            if key in records and records[key].revoked:
                continue
            if key not in ids:
                ids[key] = self.store.add_set(
                    job.entry_id, refs[key].source_sha256, job.set_version, job.step_count
                )
            self.store.add_image(ids[key], job.step_index, self.queue.results, job.result_name)
            added += 1
        return added

    def sets(self) -> list[DeskSet]:
        current = {(r.entry_id, r.set_version): r for r in self.queue.refs.current().values()}
        return [
            DeskSet(
                record,
                current.get((record.entry_id, record.set_version)),
                tuple(self.store.attempts(record.set_id)),
            )
            for record in self.store.sets()
        ]

    def image(self, attempt: Attempt) -> bytes:
        try:
            data = (self.queue.results / attempt.staging_name).read_bytes()
        except OSError as error:
            raise DeskError("thiếu tệp ảnh ở staging") from error
        if hashlib.sha256(data).hexdigest() != attempt.image_sha256:
            raise DeskError("tệp ảnh đã bị đổi so với lúc nhận (sai hash)")
        return data

    def decide(
        self,
        item: DeskSet,
        attempt: Attempt,
        decision: Decision,
        reviewer: str,
        text: str,
        checked: Collection[str],
        seconds: float = 0.0,
    ) -> None:
        text = text.strip()
        if not reviewer.strip():
            raise DeskError("chưa ghi tên người duyệt")
        if item.record.revoked:
            raise DeskError("bộ đã thu hồi")
        if len(text) > MAX_DESCRIPTION:
            raise DeskError(f"mô tả dài quá {MAX_DESCRIPTION} ký tự")
        missing = [name for name in CHECKLIST if name not in checked]
        if decision == "approved":
            if not text:
                raise DeskError("ảnh đạt phải có mô tả tiếng Việt")
            if missing:
                raise DeskError(
                    "còn mục chưa đánh dấu: " + "; ".join(CHECKLIST[m] for m in missing)
                )
            self._require_ref(item)
            self.image(attempt)
        self.store.review(attempt.image_id, decision, reviewer.strip(), text)
        self._write_log(
            image_sha256=attempt.image_sha256,
            decision=decision,
            reviewer=reviewer.strip(),
            unchecked=missing,
            seconds=round(seconds, 1),
        )
        if decision == "regenerate":
            self.queue.requeue(item.record.entry_id, item.record.set_version, attempt.step_index)

    def approve_set(self, item: DeskSet, reviewer: str) -> str:
        """Duyệt đúng nội dung đang hiện: có gì đổi kể từ lúc mở thì từ chối."""
        if not reviewer.strip():
            raise DeskError("chưa ghi tên người duyệt")
        if tuple(self.store.attempts(item.record.set_id)) != item.attempts:
            raise DeskError("hồ sơ vừa thay đổi, tải lại rồi duyệt")
        if item.state not in ("ready", "approved"):
            raise DeskError("bộ chưa đủ bước hoặc còn ảnh chưa đạt")
        ref = self._require_ref(item)
        if ref.source_sha256 != item.record.source_sha256:
            raise DeskError("bộ thuộc một clip nguồn khác")
        for attempt in item.latest.values():
            self.image(attempt)
        return self.store.approve_set(item.record.set_id, reviewer.strip())

    def revoke_set(self, item: DeskSet, reviewer: str, reason: str) -> None:
        if not reviewer.strip() or not reason.strip():
            raise DeskError("thu hồi cần tên người và lý do")
        self.store.revoke_set(item.record.set_id, reviewer.strip(), reason.strip())

    def publish(self, reviewer: str) -> str:
        if not reviewer.strip():
            raise DeskError("chưa ghi tên người duyệt")
        if not any(item.state == "approved" for item in self.sets()):
            raise DeskError("chưa có bộ nào được duyệt")
        version = datetime.now().strftime("minh-hoa-%Y%m%d-%H%M%S")
        self.store.publish(self.queue.results, version, reviewer.strip())
        return version

    def _require_ref(self, item: DeskSet) -> RefSet:
        if item.ref is None or not item.ref.is_approved:
            raise DeskError("khung tham chiếu của bộ này không còn hiệu lực")
        return item.ref

    def _write_log(self, **fields: object) -> None:
        line = {"at": datetime.now().astimezone().isoformat(timespec="seconds"), **fields}
        with self._log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")

    def report(self, vocabulary: Sequence[int]) -> dict[str, object]:
        """Số bàn giao của S38. Chỉ đếm, không có ID người hay nội dung ảnh."""
        refs = self.queue.refs.current()
        states = {(i.record.entry_id, i.record.set_version): i.state for i in self.sets()}
        by_label = {
            label: states.get((ref.entry_id, ref.set_version)) for label, ref in refs.items()
        }
        log = []
        if self._log.is_file():
            log = [json.loads(line) for line in self._log.read_text(encoding="utf-8").splitlines()]
        return {
            "vocabulary": len(vocabulary),
            "sets_approved": sum(state == "approved" for state in by_label.values()),
            "labels_without_refs": sum(label not in refs for label in vocabulary),
            "labels_without_images": sum(state is None for state in by_label.values()),
            "decisions": dict(Counter(line["decision"] for line in log)),
            "failed_checks": dict(
                Counter(
                    c for line in log if line["decision"] != "approved" for c in line["unchecked"]
                )
            ),
            "review_minutes": round(sum(line["seconds"] for line in log) / 60, 1),
            "active_snapshot": self.store.active(),
        }
