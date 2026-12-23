"""Hồ sơ duyệt ảnh minh hoạ trong PostgreSQL và phát hành snapshot (dùng cho công cụ S37/S38)."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import psycopg

from signora.retrieval.snapshot import (
    Pin,
    Snapshot,
    SnapshotError,
    SnapshotSet,
    SnapshotStep,
    image_type,
    revoke_sets,
    write_snapshot,
)

Connection = psycopg.Connection[tuple[Any, ...]]
Decision = Literal["approved", "wrong", "regenerate"]


class ReviewError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class StepImage:
    """Lần sinh mới nhất của một bước."""

    image_pk: int
    step_index: int
    attempt: int
    image_sha256: str
    staging_name: str
    status: str
    description_vi: str


def add_set(
    conn: Connection, entry_id: str, source_sha256: str, set_version: str, step_count: int
) -> int:
    row = conn.execute(
        "INSERT INTO illustration_sets (entry_id, source_sha256, set_version, step_count)"
        " VALUES (%s, %s, %s, %s) RETURNING set_pk",
        (entry_id, source_sha256, set_version, step_count),
    ).fetchone()
    assert row is not None
    return int(row[0])


def add_image(conn: Connection, set_pk: int, step_index: int, staging: Path, name: str) -> int:
    """Nhận một ảnh vừa sinh ở staging. Luôn vào trạng thái chờ duyệt, kể cả khi bước này đã
    từng được duyệt; phê duyệt cả bộ (nếu có) bị gỡ vì nội dung đã đổi."""
    data = _staged(staging, name)
    image_type(data)
    with conn.transaction():
        limit = _lock_set(conn, set_pk)
        if not 1 <= step_index <= limit:
            raise ReviewError(f"bước {step_index} ngoài phạm vi 1..{limit}")
        row = conn.execute(
            "INSERT INTO illustration_images"
            " (set_pk, step_index, attempt, image_sha256, staging_name)"
            " SELECT %s, %s, coalesce(max(attempt), 0) + 1, %s, %s"
            " FROM illustration_images WHERE set_pk = %s AND step_index = %s RETURNING image_pk",
            (set_pk, step_index, hashlib.sha256(data).hexdigest(), name, set_pk, step_index),
        ).fetchone()
        _clear_approval(conn, set_pk)
    assert row is not None
    return int(row[0])


def review_image(
    conn: Connection, image_pk: int, decision: Decision, reviewer: str, description_vi: str = ""
) -> None:
    if not reviewer.strip():
        raise ReviewError("thiếu người duyệt")
    if decision == "approved" and not description_vi.strip():
        raise ReviewError("ảnh đạt phải có mô tả")
    with conn.transaction():
        row = conn.execute(
            "SELECT set_pk, step_index FROM illustration_images WHERE image_pk = %s", (image_pk,)
        ).fetchone()
        if row is None:
            raise ReviewError("không có ảnh này")
        _lock_set(conn, row[0])
        if image_pk not in {image.image_pk for image in latest_images(conn, row[0])}:
            raise ReviewError("chỉ duyệt lần sinh mới nhất của bước")
        conn.execute(
            "UPDATE illustration_images SET status = %s, description_vi = %s, reviewer = %s,"
            " reviewed_at = now() WHERE image_pk = %s",
            (decision, description_vi.strip(), reviewer, image_pk),
        )
        conn.execute(
            "INSERT INTO illustration_reviews (image_pk, status, description_vi, reviewer)"
            " VALUES (%s, %s, %s, %s)",
            (image_pk, decision, description_vi.strip(), reviewer),
        )
        _clear_approval(conn, row[0])


def latest_images(conn: Connection, set_pk: int) -> list[StepImage]:
    rows = conn.execute(
        "SELECT DISTINCT ON (step_index) image_pk, step_index, attempt, image_sha256,"
        " staging_name, status, description_vi FROM illustration_images WHERE set_pk = %s"
        " ORDER BY step_index, attempt DESC",
        (set_pk,),
    )
    return [StepImage(*row) for row in rows]


def approve_set(conn: Connection, set_pk: int, reviewer: str) -> str:
    """Duyệt nguyên bộ khi mọi bước đều đạt. Trả digest của đúng nội dung được duyệt."""
    if not reviewer.strip():
        raise ReviewError("thiếu người duyệt")
    with conn.transaction():
        count = _lock_set(conn, set_pk)
        images = latest_images(conn, set_pk)
        if [i.step_index for i in images] != list(range(1, count + 1)):
            raise ReviewError("bộ chưa đủ bước")
        if any(image.status != "approved" for image in images):
            raise ReviewError("còn ảnh chưa đạt")
        digest = _digest(images)
        conn.execute(
            "UPDATE illustration_sets SET approved_digest = %s, approved_by = %s,"
            " approved_at = now() WHERE set_pk = %s",
            (digest, reviewer, set_pk),
        )
    return digest


def revoke_set(conn: Connection, set_pk: int, root: Path, reviewer: str, reason: str) -> None:
    """Thu hồi vĩnh viễn; muốn dùng lại phải tạo set_version mới. Ghi tệp trước khi chốt DB:
    lỗi giữa chừng thì bộ đã bị chặn ở API, chạy lại lệnh là đủ."""
    if not reviewer.strip() or not reason.strip():
        raise ReviewError("thiếu người thu hồi hoặc lý do")
    with conn.transaction():
        row = conn.execute(
            "UPDATE illustration_sets SET revoked_at = coalesce(revoked_at, now()),"
            " revoked_by = coalesce(revoked_by, %s), revoke_reason = coalesce(revoke_reason, %s)"
            " WHERE set_pk = %s RETURNING entry_id, set_version",
            (reviewer, reason, set_pk),
        ).fetchone()
        if row is None:
            raise ReviewError("không có bộ này")
        revoke_sets(root, [f"{row[0]}/{row[1]}"])


def publish_snapshot(
    conn: Connection, root: Path, staging: Path, snapshot_version: str, created_by: str
) -> Pin:
    """Xuất bộ đã duyệt mới nhất của mỗi entry. Chưa đổi snapshot đang dùng: gọi pin_snapshot."""
    with conn.transaction():
        rows = conn.execute(
            "SELECT DISTINCT ON (entry_id) set_pk, entry_id, source_sha256, set_version,"
            " approved_digest FROM illustration_sets"
            " WHERE approved_digest IS NOT NULL AND revoked_at IS NULL"
            " ORDER BY entry_id, approved_at DESC, set_pk DESC"
        ).fetchall()
        sets, images, keys = [], {}, []
        for set_pk, entry_id, source_sha256, set_version, digest in rows:
            _lock_set(conn, set_pk)
            steps = latest_images(conn, set_pk)
            if _digest(steps) != digest:
                raise ReviewError(f"bộ {entry_id}/{set_version} đổi nội dung sau khi duyệt")
            contents = [_staged(staging, step.staging_name) for step in steps]
            images.update({s.image_sha256: c for s, c in zip(steps, contents, strict=True)})
            sets.append(
                SnapshotSet(
                    entry_id=entry_id,
                    source_sha256=source_sha256,
                    set_version=set_version,
                    steps=[
                        SnapshotStep(
                            step_index=step.step_index,
                            image_sha256=step.image_sha256,
                            image_type=image_type(content),
                            description_vi=step.description_vi,
                        )
                        for step, content in zip(steps, contents, strict=True)
                    ],
                )
            )
            keys.append(set_pk)
        # write_snapshot kiểm lại hash từng ảnh so với hash lúc duyệt.
        pin = write_snapshot(root, Snapshot(snapshot_version=snapshot_version, sets=sets), images)
        conn.execute(
            "INSERT INTO illustration_snapshots (snapshot_version, snapshot_sha256, created_by)"
            " VALUES (%s, %s, %s)",
            (snapshot_version, pin.snapshot_sha256, created_by),
        )
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO illustration_snapshot_sets (snapshot_version, set_pk) VALUES (%s, %s)",
                [(snapshot_version, key) for key in keys],
            )
    return pin


def _lock_set(conn: Connection, set_pk: int) -> int:
    row = conn.execute(
        "SELECT step_count, revoked_at FROM illustration_sets WHERE set_pk = %s FOR UPDATE",
        (set_pk,),
    ).fetchone()
    if row is None:
        raise ReviewError("không có bộ này")
    if row[1] is not None:
        raise ReviewError("bộ đã thu hồi")
    return int(row[0])


def _clear_approval(conn: Connection, set_pk: int) -> None:
    conn.execute(
        "UPDATE illustration_sets SET approved_digest = NULL, approved_by = NULL,"
        " approved_at = NULL WHERE set_pk = %s",
        (set_pk,),
    )


def _digest(images: list[StepImage]) -> str:
    content = [[i.step_index, i.image_sha256, i.description_vi] for i in images]
    return hashlib.sha256(json.dumps(content, ensure_ascii=False).encode()).hexdigest()


def _staged(staging: Path, name: str) -> bytes:
    path = (staging / name).resolve()
    if not path.is_relative_to(staging.resolve()):
        raise SnapshotError("ảnh nằm ngoài thư mục staging")
    try:
        return path.read_bytes()
    except OSError as error:
        raise SnapshotError(f"không đọc được ảnh staging ({type(error).__name__})") from None
