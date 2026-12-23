import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml.illustrations import jobs as jobs_module
from ml.illustrations.jobs import BASIS_TEMPLATE, JobError, JobQueue
from ml.illustrations.prompt import build_prompt
from ml.illustrations.refs import RefSet, Workshop
from scripts.illustration_jobs import main
from tests.illustrations.synthetic import Library

cv2 = pytest.importorskip("cv2")
WORDS = ("xin_chào", "tạm_biệt", "cảm_ơn")
BASIS = {
    "batch": "pilot-1",
    "checked_on": "2026-12-24",
    "checked_by": "Người thử",
    "source_terms": "văn bản tổng hợp dùng cho test",
    "third_party_transfer": "văn bản tổng hợp dùng cho test",
    "account_settings": "văn bản tổng hợp dùng cho test",
    "conclusion": "allowed",
    "max_entries": 2,
}


@pytest.fixture(scope="module")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> Workshop:
    library = Library(tmp_path_factory.mktemp("kho"))
    for i, word in enumerate(WORDS):
        library.add(f"A000{i}", word)
    return library.workshop(WORDS)


@pytest.fixture
def shop(prepared: Workshop, tmp_path: Path) -> Workshop:
    from dataclasses import replace

    from ml.illustrations.refs import RefStore

    fresh = replace(prepared, store=RefStore(tmp_path / "refs"))
    for label_id in fresh.labels:
        _, item = fresh.build(label_id)
        assert item is not None
        if label_id != 2:  # từ thứ ba chưa duyệt
            fresh.store.review(item, True, "An")
    return fresh


@pytest.fixture
def queue(shop: Workshop, tmp_path: Path) -> Iterator[JobQueue]:
    with JobQueue(tmp_path / "work", shop.store) as made:
        write_basis(made, BASIS)
        yield made


def write_basis(queue: JobQueue, *batches: dict[str, Any]) -> None:
    path = queue.root / "legal-basis.json"
    path.write_text(json.dumps({"batches": batches}, ensure_ascii=False), encoding="utf-8")


def picture(path: Path, seed: int = 0, side: int = 600) -> Path:
    """Ảnh "AI" tổng hợp: các ô ngẫu nhiên, khác hẳn ảnh gửi."""
    blocks = np.random.default_rng(seed).integers(0, 255, (8, 8, 3), np.uint8)
    image = cv2.resize(blocks, (side, side), interpolation=cv2.INTER_NEAREST)
    path.write_bytes(cv2.imencode(".png", image)[1].tobytes())
    return path


def current(shop: Workshop, label_id: int = 0) -> RefSet:
    return shop.store.current()[label_id]


def test_nothing_moves_without_a_legal_basis(queue: JobQueue) -> None:
    path = queue.root / "legal-basis.json"
    path.unlink()
    with pytest.raises(JobError, match="căn cứ"):
        queue.enqueue("pilot-1", [0])
    path.write_text(json.dumps(BASIS_TEMPLATE), encoding="utf-8")
    with pytest.raises(JobError, match="chưa điền đủ"):
        queue.enqueue("pilot-1", [0])
    for change in (
        {"conclusion": "not_allowed"},
        {"account_settings": "TODO cài đặt của tài khoản"},
        {"source_terms": "ok"},
        {"batch": "khác"},
    ):
        write_basis(queue, BASIS | change)
        with pytest.raises(JobError):
            queue.enqueue("pilot-1", [0])
    assert queue.jobs() == []


def test_basis_withdrawn_after_enqueue_stops_sending(queue: JobQueue) -> None:
    queue.enqueue("pilot-1", [0])
    write_basis(queue, BASIS | {"conclusion": "not_allowed"})
    with pytest.raises(JobError):
        queue.take()
    assert not list(queue.root.glob("outbox/*")) and not queue.jobs("sent")


def test_outbox_holds_only_the_approved_pair_and_prompt(shop: Workshop, queue: JobQueue) -> None:
    item = current(shop)
    assert queue.enqueue("pilot-1", [0]) == len(item.steps)
    [(job, folder)] = queue.take()
    assert sorted(p.name for p in folder.iterdir()) == ["frame.png", "prompt.txt", "stick.png"]
    frame, stick = shop.store.images(item, item.steps[0])
    assert (folder / "frame.png").read_bytes() == frame
    assert (folder / "stick.png").read_bytes() == stick
    prompt = (folder / "prompt.txt").read_text(encoding="utf-8")
    assert prompt == build_prompt(1, len(item.steps))
    for secret in (item.entry_id, item.label_vi, "s-train"):
        assert secret not in prompt and secret not in str(folder.name)
    assert job.state == "sent"


def test_unapproved_replaced_or_edited_refs_are_denied(shop: Workshop, queue: JobQueue) -> None:
    with pytest.raises(JobError, match="chưa được An duyệt"):
        queue.enqueue("pilot-1", [0, 2])
    assert queue.jobs() == []  # một từ không đạt thì không xếp từ nào
    queue.enqueue("pilot-1", [0, 1])
    old = current(shop)
    frame = shop.store.directory(old) / old.steps[0].frame_name
    original = frame.read_bytes()
    frame.write_bytes(original + b"x")
    with pytest.raises(JobError, match="sai hash"):
        queue.take()
    frame.write_bytes(original)
    # An chọn mốc khác và duyệt bản mới: job của bản cũ không còn được gửi.
    new = shop.rebuild(old, old.entry_id, [12, 20, 36, 50])
    shop.store.review(new, True, "An")
    with pytest.raises(JobError, match="danh sách"):
        queue.take()
    # Job hợp lệ đứng cùng lượt với job bị chặn cũng chưa bị đánh dấu gửi.
    queue._db.execute("UPDATE jobs SET job_id = job_id + 1000 WHERE entry_id = 'A0000'")
    with pytest.raises(JobError, match="danh sách"):
        queue.take(99)
    shop.store.review(new, False, "An")
    with pytest.raises(JobError, match="chưa được An duyệt"):
        queue.take(99)
    assert not queue.jobs("sent") and not list(queue.root.glob("outbox/job-*"))


def test_resume_never_sends_twice(shop: Workshop, queue: JobQueue, tmp_path: Path) -> None:
    steps = len(current(shop).steps)
    queue.enqueue("pilot-1", [0])
    first = queue.take()[0][0]
    # Mở lại chương trình: xếp hàng lại và lấy tiếp không đụng tới job đã gửi.
    with JobQueue(queue.root, shop.store) as again:
        assert again.enqueue("pilot-1", [0]) == 0
        rest = again.take(99)
        assert len(rest) == steps - 1 and first.job_id not in {job.job_id for job, _ in rest}
        assert again.take(99) == []
    done = queue.receive(first.job_id, picture(tmp_path / "a.png"), model="fixture")
    assert queue.enqueue("pilot-1", [0]) == 0
    assert done.result_name == f"A0000/v1/step-{first.step_index:02d}/attempt-01.png"


def test_crash_between_mark_and_export_does_not_resend(
    queue: JobQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue.enqueue("pilot-1", [0])

    def crash(*_: object) -> None:
        raise OSError("mất điện")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", crash)
        with pytest.raises(OSError, match="mất điện"):
            queue.take()
    [stuck] = queue.jobs("sent")
    assert stuck.job_id not in {job.job_id for job, _ in queue.take(99)}
    queue.fail(stuck.job_id, "crash")
    assert queue.enqueue("pilot-1", [0]) == 1
    [(retry, _)] = queue.take(99)
    assert (retry.step_index, retry.attempt) == (stuck.step_index, 2)


def test_two_programs_cannot_take_the_same_job(shop: Workshop, queue: JobQueue) -> None:
    queue.enqueue("pilot-1", [0])
    waiting = queue.jobs("queued")
    with JobQueue(queue.root, shop.store) as other:
        other.take(1)
        queue.jobs = lambda state=None: waiting  # type: ignore[method-assign]
        with pytest.raises(JobError, match="đã có"):
            queue.take(1)
        del queue.jobs  # type: ignore[method-assign]
    assert len(queue.jobs("sent")) == 1
    job = waiting[0]
    with pytest.raises(sqlite3.IntegrityError):
        queue._insert("pilot-1", current(shop), current(shop).steps[0], job.attempt + 1)


def test_bad_results_are_refused_and_job_stays_open(queue: JobQueue, tmp_path: Path) -> None:
    queue.enqueue("pilot-1", [0])
    (job, folder), (other, _) = queue.take(2)
    good = picture(tmp_path / "good.png")
    bad = tmp_path / "bad.png"
    cases = {
        "không phải PNG": b"SUCCESS",
        "không mở được": good.read_bytes()[:60],
        "nhỏ hơn": picture(tmp_path / "small.png", side=200).read_bytes(),
    }
    # Trả lại chính khung gốc, dù đã phóng to và nén lại, cũng không được nhận.
    frame = cv2.imdecode(np.fromfile(folder / "frame.png", np.uint8), cv2.IMREAD_COLOR)
    echo = cv2.imencode(".jpg", cv2.resize(frame, None, fx=3, fy=3))[1].tobytes()
    cases["ảnh tham chiếu"] = echo
    for message, content in cases.items():
        bad.write_bytes(content)
        with pytest.raises(JobError, match=message):
            queue.receive(job.job_id, bad, model="fixture")
    with pytest.raises(JobError, match="không đọc được"):
        queue.receive(job.job_id, tmp_path / "không có.png", model="fixture")
    with pytest.raises(JobError, match="model"):
        queue.receive(job.job_id, good, model=" ")
    assert queue.job(job.job_id).state == "sent" and not queue.results.exists()

    queue.receive(job.job_id, good, model="fixture")
    assert not folder.exists()  # khung người thật không nằm lại outbox
    with pytest.raises(JobError, match="job khác"):
        queue.receive(other.job_id, good, model="fixture")
    with pytest.raises(JobError, match="received"):
        queue.receive(job.job_id, picture(tmp_path / "b.png", 1), model="fixture")


def test_regenerate_adds_attempt_and_keeps_history(queue: JobQueue, tmp_path: Path) -> None:
    queue.enqueue("pilot-1", [0])
    job = queue.take()[0][0]
    first = queue.receive(job.job_id, picture(tmp_path / "a.png"), model="fixture")
    before = (queue.results / str(first.result_name)).read_bytes()
    assert queue.requeue(job.entry_id, job.set_version, 1) is not None
    assert queue.requeue(job.entry_id, job.set_version, 1) is None  # bấm hai lần
    retry = next(j for j in queue.jobs("queued") if j.step_index == 1)
    assert (retry.attempt, retry.batch) == (2, "pilot-1")
    queue.take(99)
    second = queue.receive(retry.job_id, picture(tmp_path / "b.png", 1), model="fixture")
    assert second.result_name != first.result_name
    assert (queue.results / str(first.result_name)).read_bytes() == before
    with pytest.raises(JobError):
        queue.requeue(job.entry_id, "v9", 1)


def test_batch_size_and_fail_code(queue: JobQueue) -> None:
    write_basis(queue, BASIS | {"max_entries": 1})
    queue.enqueue("pilot-1", [0])
    with pytest.raises(JobError, match="tối đa 1"):
        queue.enqueue("pilot-1", [1])
    job = queue.jobs()[0]
    with pytest.raises(JobError):
        queue.fail(job.job_id, "quota")  # chưa gửi thì không thể hỏng
    queue.take()
    with pytest.raises(JobError, match="hội thoại"):
        queue.fail(job.job_id, "I cannot draw this person")
    queue.fail(job.job_id, "quota")
    assert queue.summary()["received_rate"] == 0.0


def test_prompt_change_blocks_old_jobs(queue: JobQueue, monkeypatch: pytest.MonkeyPatch) -> None:
    queue.enqueue("pilot-1", [0])
    monkeypatch.setattr(jobs_module, "prompt_sha256", lambda *_: "0" * 64)
    with pytest.raises(JobError, match="prompt đã đổi"):
        queue.take()
    assert queue.cancel_queued() > 0
    assert queue.jobs() == []


def test_command_line_round_trip(
    shop: Workshop, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    work = tmp_path / "cli"
    base = ["--work", str(work), "--refs", str(shop.store.root)]
    assert main([*base, "init"]) == 0
    assert main([*base, "init"]) == 1  # không ghi đè căn cứ đã điền
    assert main([*base, "enqueue", "--batch", "pilot-1", "--words", "không có từ này"]) == 1
    assert main([*base, "enqueue", "--batch", "pilot-1", "--words", "mẹ"]) == 1
    assert "chưa điền đủ" in capsys.readouterr().err
    assert main([*base, "status"]) == 0
    assert '"queued": 0' in capsys.readouterr().out
