import csv
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from scripts import extract_batch as batch
from signora.keypoints import cache_key, write_cache
from tests.keypoints.kp_fixtures import MODEL, fake_video, make_video, needs_model

FIELDS = [
    "video_id",
    "relative_path",
    "sha256",
    "frames_decoded",
    "width",
    "height",
    "duration_estimate",
    "row_partition",
    "signer_partition",
    "metadata_status",
]


def clip(video_id: str, signer: str = "train", row: str | None = None, **kw: Any) -> batch.Clip:
    base = batch.Clip(
        video_id, f"{video_id}.mp4", signer, row or signer, "a" * 64, 5, 640, 480, 0.2
    )
    return replace(base, **kw)


CLIPS = [
    clip("X1", "train", "excluded"),
    clip("T1", "test"),
    clip("V1", "val"),
    clip("A2"),
    clip("A1"),
    clip("X2", "val", "excluded"),
    clip("T2", "test", "excluded"),
]


def write_inventory(path: Path, rows: list[dict[str, Any]]) -> Path:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def inventory_row(video_id: str, signer: str, status: str = "labelled") -> dict[str, Any]:
    values = [video_id, f"{video_id}.mp4", "a" * 64, 5, 640, 480, 0.2, signer, signer, status]
    return dict(zip(FIELDS, values, strict=True))


def test_inventory_drops_unlabelled_and_unassigned(tmp_path: Path) -> None:
    rows = [
        inventory_row("A", "train"),
        inventory_row("B", "unknown"),
        inventory_row("C", "train", "missing_row"),
        inventory_row("D", "test"),
    ]
    clips = batch.read_inventory(write_inventory(tmp_path / "i.csv", rows))
    assert [c.video_id for c in clips] == ["A", "D"]


def test_selection_order_and_test_gate() -> None:
    chosen = batch.select_clips(CLIPS, ["train", "val"])
    assert [c.video_id for c in chosen] == ["A2", "A1", "V1", "X1", "X2"]
    assert [c.video_id for c in batch.select_clips(CLIPS, ["val"], "excluded")] == ["X2"]
    for kwargs in ({"partitions": ["train", "test"]}, {"partitions": [], "ids": ["A1", "T2"]}):
        with pytest.raises(SystemExit, match="allow-test"):
            batch.select_clips(CLIPS, **kwargs)  # type: ignore[arg-type]
    allowed = batch.select_clips(CLIPS, ["test"], allow_test=True)
    assert [c.video_id for c in allowed] == ["T1", "T2"]
    with pytest.raises(SystemExit, match="ZZ"):
        batch.select_clips(CLIPS, [], ids=["ZZ"])
    with pytest.raises(SystemExit):
        batch.select_clips(CLIPS, ["unknown"])


def test_output_location_is_guarded(tmp_path: Path) -> None:
    videos = tmp_path / "data" / "VieSign10K" / "video_raw"
    videos.mkdir(parents=True)
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    for bad in (tmp_path / "data" / "x", videos, repo / "a" / "b", batch.REPO / "cache"):
        with pytest.raises(SystemExit):
            batch.check_out(bad, videos)
    assert batch.check_out(tmp_path / "derived", videos) == (tmp_path / "derived").resolve()


def test_benchmark_sample_is_fixed_mixed_and_has_no_test() -> None:
    clips = [clip(f"M{i}", duration=1 + i / 100) for i in range(60)]
    clips += [clip(f"W{i}", "val", relative_path=f"W{i}.webm") for i in range(60)]
    clips += [clip(f"K{i}", width=3840) for i in range(10)]
    clips += [clip(f"T{i}", "test", duration=99.0) for i in range(5)]
    sample = batch.benchmark_sample(clips, 56)
    assert sample == batch.benchmark_sample(clips, 56)
    assert len({c.video_id for c in sample}) == 56
    assert all(c.signer_partition != "test" for c in sample)
    assert {f"M{i}" for i in range(54, 60)} <= {c.video_id for c in sample}
    assert sum(c.relative_path.endswith(".webm") for c in sample) == 22
    assert sum(c.width == 3840 for c in sample) >= 6


def cached(out: Path, item: batch.Clip) -> Path:
    path = batch.cache_path(out, item)
    write_cache(path, fake_video(), item.sha256, {"extract_ms": 50})
    return path


def test_resume_skips_hits_restores_manifest_and_retries_errors(tmp_path: Path) -> None:
    hit, stale, failed, fresh = clip("A1"), clip("A2"), clip("A3"), clip("T1", "test")
    cached(tmp_path, hit)
    cached(tmp_path, stale)
    stale = replace(stale, sha256="b" * 64)
    batch.save_rows(tmp_path, [batch.error_row(failed, "open_failed")])
    clips = [hit, stale, failed, fresh]
    todo, hits, skipped = batch.pending_clips(clips, tmp_path)
    assert ([c.video_id for c in todo], hits, skipped) == (["A2", "T1"], 1, 1)
    rows = batch.read_manifest(batch.manifest_path(tmp_path, "train"))
    assert rows["A1"]["status"] == "ok"  # npz có sẵn nhưng manifest chưa kịp ghi
    assert rows["A3"]["error"] == "open_failed"
    assert not batch.manifest_path(tmp_path, "test").exists()
    todo, _, _ = batch.pending_clips(clips, tmp_path, retry_errors=True)
    assert "A3" in [c.video_id for c in todo]


def test_verify_detects_damage(tmp_path: Path) -> None:
    item = clip("A1")
    path = cached(tmp_path, item)
    row = batch.ok_row(path, item)
    batch.save_rows(tmp_path, [row])
    row = batch.read_manifest(batch.manifest_path(tmp_path, "train"))["A1"]
    assert row["any_hand_rate"] == "1.0000"
    assert row["left_hand_rate"] == "0.6000"
    assert batch.verify_one(item, tmp_path, row) == "ok"
    assert batch.verify_one(item, tmp_path, None) == "missing_row"
    assert batch.verify_one(replace(item, sha256="b" * 64), tmp_path, row) == "stale_key"
    assert batch.verify_one(replace(item, frames=6), tmp_path, row) == "stats_mismatch"
    write_cache(path, fake_video(6), item.sha256)
    assert batch.verify_one(item, tmp_path, row) == "npz_sha256_mismatch"
    path.write_bytes(b"x")
    assert batch.verify_one(item, tmp_path, row) == "unreadable"


def no_init(_model: str, _log: str) -> None: ...


def crash_on_c3(item: batch.Clip, _root: Path, _out: Path) -> batch.Row:
    if item.video_id == "C3":
        os._exit(3)
    return {**item.base_row, "status": "ok"}


def test_native_crash_is_isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(batch, "_init_worker", no_init)
    monkeypatch.setattr(batch, "extract_one", crash_on_c3)
    clips = [clip(f"C{i}") for i in range(8)]
    report = batch.run_pool(clips, tmp_path, tmp_path, tmp_path, workers=2, min_free_gb=0)
    status = {row["video_id"]: row.get("error", "") for row in report.rows}
    assert len(report.rows) == 8
    assert {name for name, error in status.items() if error} == {"C3"}
    assert status["C3"] == "worker_crash"
    assert report.pending == 0


@needs_model
def test_end_to_end_interrupt_resume_and_verify(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("mediapipe")
    videos = tmp_path / "data" / "kho có dấu"
    rows = []
    for name, signer in (("A1", "train"), ("A2", "train"), ("V1", "val"), ("T1", "test")):
        path = make_video(videos / f"{name}.mp4", frames=4)
        row = inventory_row(name, signer) | {"frames_decoded": 4, "width": 96, "height": 64}
        rows.append(row | {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    rows[1]["sha256"] = "0" * 64  # nguồn bị đổi sau khi lập inventory
    out = tmp_path / "derived"
    inventory = write_inventory(tmp_path / "i.csv", rows)
    common = ["--inventory", str(inventory), "--video-root", str(videos), "--out", str(out)]
    common += ["--model", str(MODEL), "--workers", "1", "--min-free-gb", "0"]
    run = ["run", *common, "--partitions", "train,val"]
    # Hết giờ khi 2 clip đầu còn đang chạy: chờ chúng xong, không nhận clip thứ ba.
    assert batch.main([*run, "--max-minutes", "0.0005"]) == 3
    assert [p.name for p in out.rglob("*.npz")] == ["A1.npz"]
    assert batch.main(run) == 1
    produced = sorted(p.relative_to(out).as_posix() for p in out.rglob("*.npz"))
    assert produced == [f"{cache_key('')['cache_schema']}/{p}.npz" for p in ("train/A1", "val/V1")]
    manifest = batch.read_manifest(batch.manifest_path(out, "train"))
    assert manifest["A2"]["error"] == "source_sha256_mismatch"
    capsys.readouterr()
    assert batch.main(run) == 1
    assert "đã có 2, lỗi cũ bỏ qua 1, cần chạy 0" in capsys.readouterr().out
    assert batch.main(["verify", *common, "--partitions", "val"]) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["verify"] == {"ok": 1}
    assert batch.main(["verify", *common, "--partitions", "train"]) == 1


def test_low_memory_ends_the_slice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(batch, "_init_worker", no_init)
    monkeypatch.setattr(batch, "extract_one", crash_on_c3)
    monkeypatch.setattr(batch, "free_gb", lambda: 1.0)
    monkeypatch.setattr(batch, "LOW_MEMORY_SECONDS", 0.5)
    report = batch.run_pool([clip("C1")], tmp_path, tmp_path, tmp_path, workers=1, min_free_gb=5)
    assert report.low_memory
    assert (report.rows, report.pending) == ([], 1)
