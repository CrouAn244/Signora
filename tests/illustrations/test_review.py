"""Quy tắc duyệt, chạy trên cả kho trong bộ nhớ và PostgreSQL thật (khi có signora.retrieval)."""

import importlib.util
import json
import os
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import pytest

from ml.illustrations.jobs import JobQueue
from ml.illustrations.refs import Workshop
from ml.illustrations.review import (
    CHECKLIST,
    DeskError,
    DeskSet,
    PostgresStore,
    ReviewDesk,
    ReviewStore,
)
from tests.illustrations.memory_store import MemoryStore
from tests.illustrations.synthetic import BASIS, Library, picture, write_basis

pytest.importorskip("cv2")
WORDS = ("xin_chào", "tạm_biệt")


@pytest.fixture
def postgres(tmp_path: Path) -> Iterator[ReviewStore]:
    server = os.environ.get("SIGNORA_TEST_DATABASE_URL")
    if not server or importlib.util.find_spec("signora.retrieval.review_store") is None:
        pytest.skip("cần SIGNORA_TEST_DATABASE_URL và signora.retrieval.review_store")
    import psycopg

    migrate = importlib.import_module("services.api.migrate").migrate
    name = f"test_{uuid.uuid4().hex}"
    with psycopg.connect(server, autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{name}"'.encode())
        try:
            url = urlunsplit(urlsplit(server)._replace(path=f"/{name}"))
            migrate(url)
            with psycopg.connect(url, autocommit=True) as conn:
                yield PostgresStore(conn, tmp_path / "snapshots")
        finally:
            admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)'.encode())


@pytest.fixture(params=["memory", pytest.param("postgres", marks=pytest.mark.postgres)])
def store(request: pytest.FixtureRequest) -> ReviewStore:
    if request.param == "memory":
        return MemoryStore()
    found: ReviewStore = request.getfixturevalue("postgres")
    return found


@dataclass
class Room:
    shop: Workshop
    queue: JobQueue
    desk: ReviewDesk
    base: Path
    seed: int = 0

    def generate(self) -> int:
        """Lấy hết job, "sinh" ảnh tổng hợp rồi nhận về hồ sơ duyệt."""
        for job, _ in self.queue.take(99):
            self.seed += 1
            result = picture(self.base / "result.png", self.seed)
            self.queue.receive(job.job_id, result, model="fixture")
        return self.desk.sync()

    def item(self, entry_id: str = "A0000") -> DeskSet:
        return next(i for i in self.desk.sets() if i.record.entry_id == entry_id)

    def accept(self, step: int, entry_id: str = "A0000") -> None:
        item = self.item(entry_id)
        self.desk.decide(
            item, item.latest[step], "approved", "An", f"bước {step}", CHECKLIST, seconds=30
        )

    def accept_all(self, entry_id: str = "A0000") -> DeskSet:
        for step in self.item(entry_id).latest:
            self.accept(step, entry_id)
        return self.item(entry_id)


@pytest.fixture
def room(tmp_path: Path, store: ReviewStore) -> Iterator[Room]:
    library = Library(tmp_path / "kho")
    for i, word in enumerate(WORDS):
        library.add(f"A000{i}", word)
    shop = library.workshop(WORDS)
    for label_id in shop.labels:
        item = shop.build(label_id)[1]
        assert item is not None
        shop.store.review(item, True, "An")
    with JobQueue(tmp_path / "work", shop.store) as queue:
        write_basis(queue.root, BASIS)
        queue.enqueue("pilot-1", [0, 1])
        yield Room(shop, queue, ReviewDesk(store, queue), tmp_path)


def test_sync_is_idempotent_and_starts_pending(room: Room) -> None:
    added = room.generate()
    assert added == len(room.queue.jobs("received"))
    assert room.desk.sync() == 0
    item = room.item()
    assert item.state == "review"
    assert {a.status for a in item.attempts} == {"pending"}
    assert item.ref is not None and item.record.source_sha256 == item.ref.source_sha256


def test_approval_needs_everything(room: Room) -> None:
    room.generate()
    item = room.item()
    first = item.latest[1]
    for text, checked, message in (
        ("", list(CHECKLIST), "mô tả"),
        ("x" * 501, list(CHECKLIST), "500"),
        ("tay phải", [k for k in CHECKLIST if k != "identity"], "người thật"),
    ):
        with pytest.raises(DeskError, match=message):
            room.desk.decide(item, first, "approved", "An", text, checked)
    with pytest.raises(DeskError, match="tên"):
        room.desk.decide(item, first, "wrong", " ", "", [])
    (room.queue.results / first.staging_name).write_bytes(b"khac")
    with pytest.raises(DeskError, match="hash"):
        room.accept(1)
    (room.queue.results / first.staging_name).unlink()
    with pytest.raises(DeskError, match="thiếu"):
        room.accept(1)
    assert room.item().latest[1].status == "pending"


def test_whole_set_only(room: Room) -> None:
    room.generate()
    count = room.item().record.step_count
    for step in range(1, count):
        room.accept(step)
    with pytest.raises(DeskError, match="chưa đủ"):
        room.desk.approve_set(room.item(), "An")
    room.accept(count)
    assert room.item().state == "ready"
    room.desk.approve_set(room.item(), "An")
    assert room.item().state == "approved"


def test_approving_a_stale_view_is_refused(room: Room) -> None:
    room.generate()
    seen = room.accept_all()
    room.desk.decide(room.item(), seen.latest[1], "approved", "An", "mô tả khác", CHECKLIST)
    with pytest.raises(DeskError, match="vừa thay đổi"):
        room.desk.approve_set(seen, "An")


def test_regenerate_keeps_history_and_drops_approval(room: Room) -> None:
    room.generate()
    room.desk.approve_set(room.accept_all(), "An")
    item = room.item()
    old = item.latest[1]
    room.desk.decide(item, old, "regenerate", "An", old.description_vi, ["palm"])
    assert room.item().state == "waiting"
    assert room.generate() == 1
    history = room.item().history(1)
    assert [(a.attempt, a.status) for a in history] == [(1, "regenerate"), (2, "pending")]
    assert history[0].description_vi == "bước 1" and history[1].description_vi == ""
    assert room.item().state == "review"
    with pytest.raises(ValueError, match="mới nhất"):
        room.desk.decide(room.item(), history[0], "approved", "An", "cũ", CHECKLIST)


def test_replaced_reference_blocks_old_set(room: Room) -> None:
    room.generate()
    seen = room.accept_all()
    assert seen.ref is not None
    room.shop.rebuild(seen.ref, "A0000", [12, 20, 36, 50])
    item = room.item()
    assert item.ref is None
    with pytest.raises(DeskError, match="hiệu lực"):
        room.desk.approve_set(item, "An")


def test_publish_revoke_and_rollback(room: Room) -> None:
    room.generate()
    with pytest.raises(DeskError, match="chưa có bộ"):
        room.desk.publish("An")
    room.desk.approve_set(room.accept_all("A0000"), "An")
    first = room.desk.publish("An")
    assert room.desk.store.active() == (first, 1)
    with pytest.raises(DeskError, match="lý do"):
        room.desk.revoke_set(room.item(), "An", " ")
    room.desk.revoke_set(room.item(), "An", "sai hướng tay")
    assert room.desk.store.active() == (first, 0)
    room.desk.store.pin(first)  # quay về bản cũ không bật lại bộ đã thu hồi
    assert room.desk.store.active() == (first, 0)
    assert room.item().state == "revoked"
    with pytest.raises(DeskError, match="thu hồi"):
        room.accept(1)
    assert room.desk.sync() == 0


def test_published_files_hold_no_private_data(room: Room, tmp_path: Path) -> None:
    if not isinstance(room.desk.store, PostgresStore):
        pytest.skip("chỉ kho thật ghi snapshot ra đĩa")
    room.generate()
    item = room.accept_all()
    room.desk.approve_set(item, "An")
    version = room.desk.publish("An")
    folder = tmp_path / "snapshots" / "snapshots" / version
    body = (folder / "snapshot.json").read_text(encoding="utf-8")
    [stored] = json.loads(body)["sets"]
    assert (stored["entry_id"], stored["source_sha256"]) == ("A0000", item.record.source_sha256)
    assert [s["description_vi"] for s in stored["steps"]] == [
        f"bước {i}" for i in range(1, item.record.step_count + 1)
    ]
    for private in ("s-train", "prompt", "fixture", "attempt", "t_ms", '"An"'):
        assert private not in body
    published = {path.read_bytes() for path in folder.rglob("*.png")}
    assert published == {room.desk.image(a) for a in item.latest.values()}
    assert item.ref is not None
    for step in item.ref.steps:
        assert not published & set(room.shop.store.images(item.ref, step))


def test_api_library_serves_only_what_was_approved(room: Room, tmp_path: Path) -> None:
    if (
        not isinstance(room.desk.store, PostgresStore)
        or importlib.util.find_spec("services.api.illustrations") is None
    ):
        pytest.skip("cần API minh hoạ của SN-021 và kho thật")
    api = importlib.import_module("services.api.illustrations")
    catalog = importlib.import_module("signora.retrieval.catalog")
    room.generate()
    item = room.accept_all()
    room.desk.approve_set(item, "An")
    room.desk.publish("An")
    clips = {
        i.record.entry_id: catalog.Clip(
            i.record.entry_id, f"{i.record.entry_id}.mp4", 1, i.record.source_sha256, True
        )
        for i in room.desk.sets()
    }
    library = api.IllustrationLibrary(tmp_path / "snapshots", clips)
    served = library.for_clip(clips["A0000"])
    assert [s.description_vi for s in served.steps] == [a.description_vi for a in item.attempts]
    assert library.image("A0000", "v1", 1) == (room.desk.image(item.latest[1]), "image/png")
    assert library.for_clip(clips["A0001"]) is None  # đã có ảnh nhưng chưa duyệt
    room.desk.revoke_set(room.item(), "An", "thử thu hồi")
    assert api.IllustrationLibrary(tmp_path / "snapshots", clips).for_clip(clips["A0000"]) is None
    assert library.image("A0000", "v1", 1) is None


def test_report_counts(room: Room) -> None:
    room.generate()
    room.desk.approve_set(room.accept_all(), "An")
    other = room.item("A0001")
    room.desk.decide(other, other.latest[1], "wrong", "An", "", ["palm"], seconds=30)
    report = room.desk.report([0, 1, 2])
    steps = room.item().record.step_count
    assert report["vocabulary"] == 3 and report["sets_approved"] == 1
    assert report["labels_without_refs"] == 1 and report["labels_without_images"] == 0
    assert report["decisions"] == {"approved": steps, "wrong": 1}
    failed = report["failed_checks"]
    assert isinstance(failed, dict) and "palm" not in failed and failed["face"] == 1
    assert report["review_minutes"] == round((steps + 1) / 2, 1)
