"""Hàng đợi sinh ảnh: ai được gửi, đã gửi gì, nhận về gì. Module này không gọi dịch vụ nào.

<root>/legal-basis.json   căn cứ gửi ảnh theo lô, do An ghi; thiếu thì không lô nào được lấy ra
<root>/jobs.sqlite        trạng thái job
<root>/outbox/job-NNNNN/  đúng ba tệp được phép gửi: frame.png, stick.png, prompt.txt
<root>/results/<entry_id>/<set_version>/step-NN/attempt-NN.<đuôi>

queued -> sent -> received | failed. Job ở `sent` nghĩa là ảnh có thể đã rời máy: chạy lại không
bao giờ tự gửi lần nữa, An phải xác nhận hỏng (fail) thì mới có lần thử mới.
"""

import hashlib
import json
import shutil
import sqlite3
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal, Self, get_args
from uuid import uuid4

from pydantic import Field, ValidationError, field_validator

from ml.illustrations.prompt import PROMPT_VERSION, build_prompt, prompt_sha256
from ml.illustrations.refs import RefError, RefSet, RefStep, RefStore
from signora.contracts.sequence import Strict

DEFAULT_WORK = Path("D:/signora-derived/illustration-work")
PILOT_ENTRIES = 5  # lô thật đầu tiên tối đa 5 từ
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # trùng trần ảnh của snapshot phục vụ
MIN_SIDE = 512
SAME_IMAGE = 6.0  # chênh lệch xám trung bình (0-255) trên ảnh 32x32; thấp hơn là trả lại ảnh gửi

State = Literal["queued", "sent", "received", "failed"]


class JobError(ValueError):
    pass


class LegalBasis(Strict):
    """Mục 10 docs/data/viesign-audit.md. Ghi kết luận, không ghi thông tin đăng nhập."""

    batch: str = Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")
    checked_on: date
    checked_by: str = Field(min_length=1)
    source_terms: str = Field(min_length=20)  # điều khoản VieSign/YouTube/QIPEDC
    third_party_transfer: str = Field(min_length=20)  # vì sao được gửi cho Google
    account_settings: str = Field(min_length=20)  # dùng dữ liệu để huấn luyện, lưu hội thoại
    conclusion: Literal["allowed", "not_allowed"]
    max_entries: int = Field(default=PILOT_ENTRIES, ge=1)

    @field_validator("checked_by", "source_terms", "third_party_transfer", "account_settings")
    @classmethod
    def _written(cls, text: str) -> str:
        if text.strip().startswith("TODO") or len(text.strip()) != len(text):
            raise ValueError("chưa điền")
        return text


class _BasisFile(Strict):
    batches: list[LegalBasis]


BASIS_TEMPLATE = {
    "batches": [
        {
            "batch": "pilot-1",
            "checked_on": "TODO năm-tháng-ngày",
            "checked_by": "TODO",
            "source_terms": "TODO điều khoản nguồn cho phép dùng khung hình thế nào",
            "third_party_transfer": "TODO căn cứ gửi khung hình có mặt người cho Google",
            "account_settings": "TODO cài đặt dùng dữ liệu và lưu hội thoại của tài khoản",
            "conclusion": "not_allowed",
            "max_entries": PILOT_ENTRIES,
        }
    ]
}


def require_basis(root: Path, batch: str) -> LegalBasis:
    path = root / "legal-basis.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))["batches"]
        entry = next((item for item in raw if item.get("batch") == batch), None)
        if entry is None:
            raise JobError(f"legal-basis.json chưa có lô {batch}")
        basis = LegalBasis.model_validate(entry)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, AttributeError) as error:
        raise JobError("chưa có căn cứ gửi ảnh: thiếu hoặc hỏng legal-basis.json") from error
    except ValidationError as error:
        fields = sorted({str(item["loc"][0]) for item in error.errors() if item["loc"]})
        raise JobError(f"căn cứ của lô {batch} chưa điền đủ: {', '.join(fields)}") from error
    if basis.conclusion != "allowed":
        raise JobError(f"lô {batch} kết luận không được gửi")
    return basis


@dataclass(frozen=True, slots=True)
class Job:
    job_id: int
    batch: str
    entry_id: str
    set_version: str
    step_index: int
    step_count: int
    attempt: int
    frame_sha256: str
    stick_sha256: str
    prompt_version: str
    prompt_sha256: str
    state: State
    model: str | None
    session_ref: str | None
    sent_at: str | None
    finished_at: str | None
    result_sha256: str | None
    result_name: str | None  # tương đối so với results/
    error_code: str | None

    @property
    def folder(self) -> str:
        return f"job-{self.job_id:05d}"


_COLUMNS = ", ".join(Job.__dataclass_fields__)
_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch TEXT NOT NULL,
    entry_id TEXT NOT NULL,
    set_version TEXT NOT NULL,
    step_index INTEGER NOT NULL CHECK (step_index >= 1),
    step_count INTEGER NOT NULL CHECK (step_count >= step_index),
    attempt INTEGER NOT NULL CHECK (attempt >= 1),
    frame_sha256 TEXT NOT NULL,
    stick_sha256 TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    prompt_sha256 TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'queued' CHECK (state IN ('queued','sent','received','failed')),
    model TEXT,
    session_ref TEXT,
    sent_at TEXT,
    finished_at TEXT,
    result_sha256 TEXT UNIQUE,
    result_name TEXT UNIQUE,
    error_code TEXT,
    UNIQUE (entry_id, set_version, step_index, attempt),
    CHECK ((state = 'received') = (result_sha256 IS NOT NULL AND result_name IS NOT NULL)),
    CHECK ((state = 'failed') = (error_code IS NOT NULL)),
    CHECK ((state = 'queued') = (sent_at IS NULL))
);
CREATE UNIQUE INDEX IF NOT EXISTS jobs_one_open
    ON jobs (entry_id, set_version, step_index) WHERE state IN ('queued', 'sent');
"""


class JobQueue:
    def __init__(self, root: Path, refs: RefStore) -> None:
        self.root = RefStore(root).root  # cùng quy tắc: ngoài Git, ngoài data/
        self.refs = refs
        self.results = self.root / "results"
        self.root.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.root / "jobs.sqlite", isolation_level=None, timeout=10)
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")

    def _select(self, where: str = "1", *values: object) -> list[Job]:
        rows = self._db.execute(
            f"SELECT {_COLUMNS} FROM jobs WHERE {where} ORDER BY job_id", values
        )
        return [Job(*row) for row in rows]

    def jobs(self, state: State | None = None) -> list[Job]:
        return self._select() if state is None else self._select("state = ?", state)

    def job(self, job_id: int) -> Job:
        found = self._select("job_id = ?", job_id)
        if not found:
            raise JobError(f"không có job {job_id}")
        return found[0]

    # --- xếp hàng -----------------------------------------------------------------------------

    def enqueue(self, batch: str, label_ids: Collection[int]) -> int:
        """Thêm bước chưa có ảnh của các bộ khung đã duyệt. Chạy lại không tạo job trùng.

        Bước có lần thử cuối hỏng thì được thử lại; bước đã nhận ảnh chỉ sinh lại qua requeue().
        """
        basis = require_basis(self.root, batch)
        sets = {i: self._approved(self.refs.current().get(i), i) for i in sorted(set(label_ids))}
        with self._transaction():
            entries = {job.entry_id for job in self._select("batch = ?", batch)}
            entries |= {item.entry_id for item in sets.values()}
            if len(entries) > basis.max_entries:
                raise JobError(f"lô {batch} tối đa {basis.max_entries} từ, đang xin {len(entries)}")
            added = 0
            for item in sets.values():
                for step in item.steps:
                    last = self._last(item.entry_id, item.set_version, step.step_index)
                    if last is None or last.state == "failed":
                        self._insert(batch, item, step, last.attempt + 1 if last else 1)
                        added += 1
        return added

    def requeue(self, entry_id: str, set_version: str, step_index: int) -> int | None:
        """Người duyệt yêu cầu sinh lại: thêm lần thử mới trong cùng lô. None nếu đã xếp sẵn."""
        item = next(
            (
                s
                for s in self.refs.current().values()
                if (s.entry_id, s.set_version) == (entry_id, set_version)
            ),
            None,
        )
        item = self._approved(item, entry_id)
        with self._transaction():
            last = self._last(entry_id, set_version, step_index)
            if last is None:
                raise JobError("bước này chưa từng được sinh")
            if last.state in ("queued", "sent"):
                return None
            return self._insert(last.batch, item, item.steps[step_index - 1], last.attempt + 1)

    def _approved(self, item: RefSet | None, name: object) -> RefSet:
        if item is None:
            raise JobError(f"{name}: không có bộ khung hiện hành")
        if not item.is_approved:
            raise JobError(f"{item.label_vi}: khung chưa được An duyệt")
        return item

    def _last(self, entry_id: str, set_version: str, step_index: int) -> Job | None:
        found = self._select(
            "entry_id = ? AND set_version = ? AND step_index = ?", entry_id, set_version, step_index
        )
        return max(found, key=lambda job: job.attempt, default=None)

    def _insert(self, batch: str, item: RefSet, step: RefStep, attempt: int) -> int:
        count = len(item.steps)
        cursor = self._db.execute(
            "INSERT INTO jobs (batch, entry_id, set_version, step_index, step_count, attempt,"
            " frame_sha256, stick_sha256, prompt_version, prompt_sha256)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                batch,
                item.entry_id,
                item.set_version,
                step.step_index,
                count,
                attempt,
                step.frame_sha256,
                step.stick_sha256,
                PROMPT_VERSION,
                prompt_sha256(step.step_index, count),
            ),
        )
        assert cursor.lastrowid is not None
        return cursor.lastrowid

    # --- gửi ----------------------------------------------------------------------------------

    def take(self, count: int = 1) -> list[tuple[Job, Path]]:
        """Đánh dấu đã gửi rồi mới đưa tệp ra outbox: hỏng giữa chừng thì thà không gửi.

        Một job không còn đủ điều kiện thì cả lượt bị từ chối, chưa job nào được đánh dấu.
        """
        taken = []
        ready = [(job, self._payload(job)) for job in self.jobs("queued")[:count]]
        for job, (frame, stick, prompt) in ready:
            folder = self.root / "outbox" / job.folder
            if folder.exists():
                raise JobError(f"outbox/{job.folder} đã có")
            temporary = self.root / "outbox" / f".tmp-{uuid4().hex}"
            temporary.mkdir(parents=True)
            (temporary / "frame.png").write_bytes(frame)
            (temporary / "stick.png").write_bytes(stick)
            (temporary / "prompt.txt").write_text(prompt, encoding="utf-8", newline="\n")
            changed = self._db.execute(
                "UPDATE jobs SET state = 'sent', sent_at = ? WHERE job_id = ? AND state = 'queued'",
                (_now(), job.job_id),
            )
            if changed.rowcount != 1:  # cửa sổ khác vừa lấy mất
                shutil.rmtree(temporary)
                continue
            temporary.rename(folder)
            taken.append((self.job(job.job_id), folder))
        return taken

    def _payload(self, job: Job) -> tuple[bytes, bytes, str]:
        """Kiểm lại toàn bộ điều kiện gửi ngay trước khi gửi."""
        require_basis(self.root, job.batch)
        item = next((s for s in self.refs.current().values() if s.entry_id == job.entry_id), None)
        item = self._approved(item, job.entry_id)
        step = next((s for s in item.steps if s.step_index == job.step_index), None)
        if (
            step is None
            or item.set_version != job.set_version
            or (step.frame_sha256, step.stick_sha256) != (job.frame_sha256, job.stick_sha256)
        ):
            raise JobError(f"job {job.job_id}: ảnh không nằm trong danh sách đang được duyệt")
        if prompt_sha256(job.step_index, job.step_count) != job.prompt_sha256:
            raise JobError(f"job {job.job_id}: mẫu prompt đã đổi, huỷ job rồi xếp lại")
        try:
            frame, stick = self.refs.images(item, step)
        except RefError as error:
            raise JobError(f"job {job.job_id}: {error}") from error
        return frame, stick, build_prompt(job.step_index, job.step_count)

    # --- nhận ---------------------------------------------------------------------------------

    def receive(
        self, job_id: int, file: Path, *, model: str, session_ref: str | None = None
    ) -> Job:
        """Nhận tệp ảnh thật. Tệp không đạt thì báo lỗi, job vẫn ở `sent` để nhận lại hoặc fail."""
        job = self.job(job_id)
        if job.state != "sent":
            raise JobError(f"job {job_id} đang ở {job.state}, chỉ nhận ảnh cho job đã gửi")
        if not model.strip():
            raise JobError("cần ghi model hoặc công cụ đã sinh ảnh")
        try:
            data = file.read_bytes()
        except OSError as error:
            raise JobError(f"không đọc được tệp kết quả ({type(error).__name__})") from error
        extension = check_result(data, self._sent_images(job))
        digest = hashlib.sha256(data).hexdigest()
        if self._select("result_sha256 = ?", digest):
            raise JobError("ảnh này đã nhận cho một job khác")
        name = (
            f"{job.entry_id}/{job.set_version}/step-{job.step_index:02d}/"
            f"attempt-{job.attempt:02d}.{extension}"
        )
        target = self.results / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise JobError(f"results/{name} đã có nội dung khác")
        else:
            partial = target.with_name(f".{uuid4().hex}.tmp")
            partial.write_bytes(data)
            partial.rename(target)
        self._finish(
            job_id,
            "state = 'received', result_sha256 = ?, result_name = ?, model = ?, session_ref = ?",
            (digest, name, model.strip(), session_ref),
        )
        self._clean(job)
        return self.job(job_id)

    def fail(self, job_id: int, code: str) -> None:
        """An xác nhận lần gửi này không có ảnh dùng được. enqueue() sẽ tạo lần thử mới."""
        if not code.replace("_", "").replace("-", "").isalnum() or len(code) > 40:
            raise JobError("mã lỗi chỉ gồm chữ, số, gạch nối; không dán nội dung hội thoại")
        job = self.job(job_id)
        self._finish(job_id, "state = 'failed', error_code = ?", (code,))
        self._clean(job)

    def cancel_queued(self) -> int:
        """Bỏ mọi job chưa gửi, ví dụ khi đổi mẫu prompt hoặc thu hồi căn cứ."""
        return self._db.execute("DELETE FROM jobs WHERE state = 'queued'").rowcount

    def _finish(self, job_id: int, change: str, values: tuple[Any, ...]) -> None:
        cursor = self._db.execute(
            f"UPDATE jobs SET {change}, finished_at = ? WHERE job_id = ? AND state = 'sent'",
            (*values, _now(), job_id),
        )
        if cursor.rowcount != 1:
            raise JobError(f"job {job_id} không ở trạng thái đã gửi")

    def _clean(self, job: Job) -> None:
        # Ảnh người thật không nằm lại outbox sau khi job kết thúc.
        shutil.rmtree(self.root / "outbox" / job.folder, ignore_errors=True)

    def _sent_images(self, job: Job) -> list[bytes]:
        folder = self.root / "outbox" / job.folder
        return [p.read_bytes() for p in (folder / "frame.png", folder / "stick.png") if p.is_file()]

    def summary(self) -> dict[str, object]:
        jobs = self.jobs()
        states = {name: sum(j.state == name for j in jobs) for name in get_args(State)}
        done = states["received"] + states["failed"]
        minutes = sorted(
            (
                datetime.fromisoformat(j.finished_at) - datetime.fromisoformat(j.sent_at)
            ).total_seconds()
            / 60
            for j in jobs
            if j.state == "received" and j.sent_at and j.finished_at
        )
        return {
            **states,
            "entries": len({j.entry_id for j in jobs}),
            "received_rate": round(states["received"] / done, 3) if done else None,
            "median_minutes": round(minutes[len(minutes) // 2], 1) if minutes else None,
        }


def check_result(data: bytes, sent: list[bytes]) -> str:
    """Đuôi tệp nếu là ảnh mở được, đủ lớn và không phải chính ảnh đã gửi."""
    import cv2
    import numpy as np

    kinds = {b"\x89PNG\r\n\x1a\n": "png", b"\xff\xd8\xff": "jpg"}
    extension = next((e for magic, e in kinds.items() if data.startswith(magic)), None)
    if extension is None and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        extension = "webp"
    if extension is None:
        raise JobError("tệp kết quả không phải PNG, JPEG hay WebP")
    if len(data) > MAX_IMAGE_BYTES:
        raise JobError("ảnh lớn hơn 10 MB")

    def thumbnail(content: bytes) -> Any:
        image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise JobError("ảnh hỏng, không mở được")
        small = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float64)
        return image.shape, small

    shape, small = thumbnail(data)
    if min(shape) < MIN_SIDE:
        raise JobError(f"ảnh nhỏ hơn {MIN_SIDE} pixel")
    for original in sent:
        if np.abs(small - thumbnail(original)[1]).mean() < SAME_IMAGE:
            raise JobError("kết quả gần như là ảnh tham chiếu, không phải ảnh sinh mới")
    return extension


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")
