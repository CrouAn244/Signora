"""Hồ sơ duyệt ảnh (PostgreSQL thật) và phát hành snapshot; ảnh là byte tổng hợp."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg
import pytest

from signora.retrieval.review_store import (
    ReviewError,
    add_image,
    add_set,
    approve_set,
    latest_images,
    publish_snapshot,
    review_image,
    revoke_set,
)
from signora.retrieval.snapshot import SnapshotError, pin_snapshot, read_active, revoke_sets

pytestmark = pytest.mark.postgres
SHA = "b" * 64


@dataclass
class Desk:
    conn: psycopg.Connection[Any]
    staging: Path
    root: Path
    count: int = 0

    def new_set(self, version: str = "v1", steps: int = 2, entry: str = "W0001B") -> int:
        return add_set(self.conn, entry, SHA, version, steps)

    def image(self, set_pk: int, step: int, content: bytes | None = None) -> int:
        self.count += 1
        name = f"ảnh {self.count}.png"
        data = content or b"\x89PNG\r\n\x1a\n" + str(self.count).encode()
        (self.staging / name).write_bytes(data)
        return add_image(self.conn, set_pk, step, self.staging, name)

    def approved(self, version: str = "v1", steps: int = 2, entry: str = "W0001B") -> int:
        set_pk = self.new_set(version, steps, entry)
        for step in range(1, steps + 1):
            review_image(self.conn, self.image(set_pk, step), "approved", "An", f"bước {step}")
        approve_set(self.conn, set_pk, "An")
        return set_pk

    def publish(self, version: str) -> list[str]:
        publish_snapshot(self.conn, self.root, self.staging, version, "An")
        pin_snapshot(self.root, version)
        return [item.set_id for item in read_active(self.root)[0].sets]


@pytest.fixture
def desk(database: str, tmp_path: Path) -> Any:
    (tmp_path / "staging").mkdir()
    with psycopg.connect(database, autocommit=True) as conn:
        yield Desk(conn, tmp_path / "staging", tmp_path / "snap")


def test_publish_contains_only_whole_approved_sets(desk: Desk) -> None:
    desk.approved()
    waiting = desk.new_set(entry="W0002B")
    for step in (1, 2):
        review_image(desk.conn, desk.image(waiting, step), "approved", "An", "mô tả")
    assert desk.publish("s1") == ["W0001B/v1"], "đủ ảnh đạt nhưng chưa duyệt cả bộ"
    text = (desk.root / "snapshots/s1/snapshot.json").read_text(encoding="utf-8")
    assert "An" not in json.loads(text)["sets"][0].values() and "staging" not in text
    assert len(list((desk.root / "snapshots/s1/images").iterdir())) == 2


def test_set_needs_every_step_approved(desk: Desk) -> None:
    set_pk = desk.new_set()
    review_image(desk.conn, desk.image(set_pk, 1), "approved", "An", "bước 1")
    with pytest.raises(ReviewError, match="đủ bước"):
        approve_set(desk.conn, set_pk, "An")
    second = desk.image(set_pk, 2)
    for decision in ("wrong", "regenerate"):
        review_image(desk.conn, second, decision, "An")
        with pytest.raises(ReviewError, match="chưa đạt"):
            approve_set(desk.conn, set_pk, "An")
    with pytest.raises(ReviewError, match="ngoài phạm vi"):
        desk.image(set_pk, 3)
    with pytest.raises(ReviewError, match="mô tả"):
        review_image(desk.conn, second, "approved", "An", " ")


def test_regenerated_image_does_not_inherit_approval(desk: Desk) -> None:
    set_pk = desk.approved()
    first = latest_images(desk.conn, set_pk)[1]
    desk.image(set_pk, 2)
    latest = latest_images(desk.conn, set_pk)[1]
    assert (latest.attempt, latest.status, latest.description_vi) == (2, "pending", "")
    assert desk.publish("s1") == []
    with pytest.raises(ReviewError, match="chưa đạt"):
        approve_set(desk.conn, set_pk, "An")
    with pytest.raises(ReviewError, match="mới nhất"):
        review_image(desk.conn, first.image_pk, "approved", "An", "cũ")
    old = desk.conn.execute(
        "SELECT status, description_vi FROM illustration_images WHERE image_pk = %s",
        (first.image_pk,),
    ).fetchone()
    assert old == ("approved", "bước 2"), "lịch sử phải còn"


def test_later_edit_removes_set_approval_and_keeps_log(desk: Desk) -> None:
    set_pk = desk.approved()
    image = latest_images(desk.conn, set_pk)[0]
    review_image(desk.conn, image.image_pk, "approved", "An", "mô tả sửa lại")
    assert desk.publish("s1") == []
    log = desk.conn.execute(
        "SELECT description_vi FROM illustration_reviews WHERE image_pk = %s ORDER BY review_pk",
        (image.image_pk,),
    ).fetchall()
    assert log == [("bước 1",), ("mô tả sửa lại",)]


def test_staging_changed_after_approval_blocks_publish(desk: Desk) -> None:
    set_pk = desk.approved()
    name = latest_images(desk.conn, set_pk)[0].staging_name
    (desk.staging / name).write_bytes(b"\x89PNG\r\n\x1a\nkhac")
    with pytest.raises(SnapshotError, match="hash"):
        desk.publish("s1")
    assert not (desk.root / "snapshots/s1").exists()
    (desk.staging / name).unlink()
    with pytest.raises(SnapshotError, match="staging"):
        desk.publish("s1")


def test_revocation_is_permanent_across_snapshots(desk: Desk) -> None:
    old = desk.approved("v1")
    assert desk.publish("s1") == ["W0001B/v1"]
    desk.approved("v2")
    assert desk.publish("s2") == ["W0001B/v2"]
    revoke_set(desk.conn, old, desk.root, "An", "sai hướng tay")
    pin_snapshot(desk.root, "s1")
    snapshot, _, revoked = read_active(desk.root)
    assert {item.set_id for item in snapshot.sets} <= revoked
    with pytest.raises(ReviewError, match="thu hồi"):
        approve_set(desk.conn, old, "An")
    with pytest.raises(ReviewError, match="thu hồi"):
        desk.image(old, 1)
    revoke_set(desk.conn, old, desk.root, "Khác", "lần hai")
    who = desk.conn.execute(
        "SELECT revoked_by FROM illustration_sets WHERE set_pk = %s", (old,)
    ).fetchone()
    assert who == ("An",)


def test_snapshot_is_immutable_and_corrupt_revocations_are_not_overwritten(desk: Desk) -> None:
    desk.approved()
    desk.publish("s1")
    with pytest.raises(SnapshotError, match="đã có"):
        desk.publish("s1")
    (desk.root / "revoked.json").write_text("{hỏng", encoding="utf-8")
    with pytest.raises(ValueError):
        revoke_sets(desk.root, ["W0001B/v1"])
    assert (desk.root / "revoked.json").read_text(encoding="utf-8") == "{hỏng"


def test_bad_staging_input_rejected(desk: Desk) -> None:
    set_pk = desk.new_set()
    with pytest.raises(SnapshotError, match="PNG"):
        desk.image(set_pk, 1, b"khong phai anh")
    (desk.staging.parent / "ngoai.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(SnapshotError, match="ngoài"):
        add_image(desk.conn, set_pk, 1, desk.staging, "../ngoai.png")
    with pytest.raises(psycopg.errors.CheckViolation):
        desk.conn.execute("UPDATE illustration_sets SET approved_by = 'x'")
