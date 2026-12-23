"""Trích keypoint hàng loạt từ kho VieSign ra cache ngoài Git (SN-008, SN-009).

  benchmark                      đo tốc độ, RAM, tỉ lệ mất điểm trên mẫu clip train/val
  run --partitions train,val     trích, tự bỏ qua clip đã có; test cần thêm --allow-test
  verify --partitions train,val  đọc lại toàn bộ cache, so sha256 với manifest

Mã thoát của run: 0 xong hết, 1 có clip lỗi, 3 còn việc (hết --max-minutes), 75 thiếu RAM.
Chỉ in số tổng hợp. Cache: <out>/<cache_schema>/<signer_partition>/<video_id>.npz, manifest
cạnh đó. Signer test nằm ở thư mục và manifest riêng.
"""

import argparse
import csv
import ctypes
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from signora.contracts.codec import POSE_SLICE
from signora.keypoints import (
    CACHE_SCHEMA,
    CacheError,
    VideoError,
    cache_key,
    extract_video,
    load_model,
    read_cache,
    read_cache_meta,
    write_cache,
)

REPO = Path(__file__).resolve().parents[1]
PARTITIONS = ("train", "val", "test")
VIDEO_SUBDIR = Path("data/VieSign10K/VieSign10K/video_raw")
DEFAULT_OUT = Path("D:/signora-derived/keypoints")
DEFAULT_MODEL = Path("D:/signora-smoke/models/holistic_landmarker.task")
SEED = 20261224
LOW_MEMORY_SECONDS = 10  # thiếu RAM lâu hơn thì kết thúc đợt để tiến trình con trả bộ nhớ
KEY_COLUMNS = ("source_sha256", "cache_schema", "extractor_version", "asset_sha256")
RATE_COLUMNS = (
    "pose_rate",
    "left_hand_rate",
    "right_hand_rate",
    "any_hand_rate",
    "both_hands_rate",
    "face_rate",
    "pose_points_masked_rate",
)
COLUMNS = (
    "video_id",
    "relative_path",
    "signer_partition",
    "row_partition",
    "status",
    "error",
    *KEY_COLUMNS,
    "npz_sha256",
    "npz_bytes",
    "frames",
    "width",
    "height",
    "fps_nominal",
    "timestamp_source",
    "duration_ms",
    *RATE_COLUMNS,
    "extract_ms",
)
Row = dict[str, str]


@dataclass(frozen=True, slots=True)
class Clip:
    video_id: str
    relative_path: str
    signer_partition: str
    row_partition: str
    sha256: str
    frames: int
    width: int
    height: int
    duration: float

    @property
    def base_row(self) -> Row:
        return {
            "video_id": self.video_id,
            "relative_path": self.relative_path,
            "signer_partition": self.signer_partition,
            "row_partition": self.row_partition,
        }


# --- Chọn clip và đường dẫn ---------------------------------------------------------------------


def read_inventory(path: Path) -> list[Clip]:
    """Chỉ trả clip có nhãn và signer đã gán train/val/test."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [
            Clip(
                row["video_id"],
                row["relative_path"],
                row["signer_partition"],
                row["row_partition"],
                row["sha256"],
                int(row["frames_decoded"]),
                int(row["width"]),
                int(row["height"]),
                float(row["duration_estimate"]),
            )
            for row in csv.DictReader(handle)
            if row["metadata_status"] == "labelled" and row["signer_partition"] in PARTITIONS
        ]


def select_clips(
    clips: list[Clip],
    partitions: list[str],
    rows: str = "all",
    ids: list[str] | None = None,
    allow_test: bool = False,
) -> list[Clip]:
    """Thứ tự: SI447 trước, excluded sau; trong mỗi nhóm theo thứ tự partitions."""
    if ids:
        by_id = {clip.video_id: clip for clip in clips}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise SystemExit(f"{len(missing)} id không có nhãn hoặc chưa gán signer: {missing[:5]}")
        chosen = [by_id[i] for i in dict.fromkeys(ids)]
    else:
        unknown = set(partitions) - set(PARTITIONS)
        if unknown or not partitions:
            raise SystemExit(f"partition phải thuộc {PARTITIONS}, nhận {sorted(unknown)}")
        chosen = [
            clip
            for excluded in (False, True)
            for partition in partitions
            for clip in clips
            if clip.signer_partition == partition
            and (clip.row_partition == "excluded") is excluded
            and rows in ("all", "excluded" if excluded else "si447")
        ]
    if not allow_test and any(clip.signer_partition == "test" for clip in chosen):
        raise SystemExit("có clip của signer test: cần --allow-test")
    return chosen


def find_video_root(start: Path = REPO) -> Path:
    for parent in (start, *start.parents):
        if (parent / VIDEO_SUBDIR).is_dir():
            return parent / VIDEO_SUBDIR
    raise SystemExit("không thấy data/VieSign10K; dùng --video-root")


def check_out(out: Path, video_root: Path) -> Path:
    """Từ chối ghi vào data/ hoặc bất kỳ repo Git nào."""
    out = out.resolve()
    root = video_root.resolve()
    data = next((p for p in root.parents if p.name.lower() == "data"), root)
    if out.is_relative_to(data) or out.is_relative_to(REPO):
        raise SystemExit(f"không được ghi cache vào {out}")
    if any((parent / ".git").exists() for parent in (out, *out.parents)):
        raise SystemExit(f"{out} nằm trong một repo Git")
    return out


def cache_path(out: Path, clip: Clip) -> Path:
    return out / CACHE_SCHEMA / clip.signer_partition / f"{clip.video_id}.npz"


def manifest_path(out: Path, partition: str) -> Path:
    return out / CACHE_SCHEMA / f"manifest-{partition}.csv"


# --- Manifest -----------------------------------------------------------------------------------


def read_manifest(path: Path) -> dict[str, Row]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["video_id"]: row for row in csv.DictReader(handle)}


def write_manifest(path: Path, rows: dict[str, Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS, restval="", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))
    os.replace(temporary, path)


def same_key(row: Row, clip: Clip) -> bool:
    return all(row.get(name) == value for name, value in cache_key(clip.sha256).items())


def ok_row(path: Path, clip: Clip) -> Row:
    """Đọc lại toàn bộ tệp vừa ghi (hoặc có sẵn) rồi tính thống kê."""
    data = path.read_bytes()
    cached = read_cache(path, clip.sha256)
    raw = cached.raw
    left = np.isfinite(raw["left_hand"]).all(axis=(1, 2))
    right = np.isfinite(raw["right_hand"]).all(axis=(1, 2))
    pose = np.isfinite(raw["pose"]).all(axis=(1, 2))
    rates = (
        pose.mean(),
        left.mean(),
        right.mean(),
        (left | right).mean(),
        (left & right).mean(),
        np.isfinite(raw["face"]).all(axis=(1, 2)).mean(),
        1.0 - cached.arrays().mask[:, POSE_SLICE].mean(),
    )
    return {
        **clip.base_row,
        **cache_key(clip.sha256),
        "status": "ok",
        "error": "",
        "npz_sha256": hashlib.sha256(data).hexdigest(),
        "npz_bytes": str(len(data)),
        "frames": str(len(cached.t_ms)),
        "width": str(cached.meta["width"]),
        "height": str(cached.meta["height"]),
        "fps_nominal": f"{cached.meta['fps_nominal']:.4f}",
        "timestamp_source": str(cached.meta["timestamp_source"]),
        "duration_ms": str(int(cached.t_ms[-1])),
        "extract_ms": str(cached.meta.get("extract_ms", "")),
        **{name: f"{value:.4f}" for name, value in zip(RATE_COLUMNS, rates, strict=True)},
    }


def error_row(clip: Clip, code: str) -> Row:
    return {**clip.base_row, **cache_key(clip.sha256), "status": "error", "error": code}


# --- Tiến trình con -----------------------------------------------------------------------------

_MODEL = b""


def _init_worker(model_path: str, stderr_path: str) -> None:
    """MediaPipe ghi log C++ thẳng ra fd 2: dồn vào tệp để stdout/stderr chỉ còn số tổng hợp."""
    global _MODEL
    _MODEL = load_model(model_path)
    log = os.open(stderr_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    os.dup2(log, 2)
    os.close(log)


def extract_one(clip: Clip, video_root: Path, out: Path) -> Row:
    source = video_root / clip.relative_path
    try:
        with source.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != clip.sha256:
            return error_row(clip, "source_sha256_mismatch")
        started = time.perf_counter()
        video = extract_video(source, _MODEL)
        elapsed = round(1000 * (time.perf_counter() - started))
        if len(video.arrays) != clip.frames:
            return error_row(clip, f"frame_count:{len(video.arrays)}!={clip.frames}")
        if (video.arrays.width, video.arrays.height) != (clip.width, clip.height):
            return error_row(clip, "size_mismatch")
        path = cache_path(out, clip)
        extra = {**clip.base_row, "extract_ms": elapsed}
        write_cache(path, video, clip.sha256, dict(extra))
        return ok_row(path, clip)
    except VideoError as error:
        return error_row(clip, error.code)
    except Exception as error:  # một clip hỏng không được làm dừng cả đợt
        return error_row(clip, type(error).__name__)


# --- RAM (Windows) ------------------------------------------------------------------------------


def free_gb() -> float:
    if sys.platform != "win32":
        return float("inf")

    class Status(ctypes.Structure):
        _fields_ = (
            ("length", ctypes.c_ulong),
            ("load", ctypes.c_ulong),
            *((name, ctypes.c_ulonglong) for name in ("total", "avail", "a", "b", "c", "d", "e")),
        )

    status = Status(length=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return float(status.avail) / 2**30


# --- Chạy hàng loạt -----------------------------------------------------------------------------


@dataclass(slots=True)
class RunReport:
    rows: list[Row]
    pending: int
    seconds: float
    min_free_gb: float
    low_memory: bool


def run_pool(
    clips: list[Clip],
    video_root: Path,
    out: Path,
    model: Path,
    *,
    workers: int,
    min_free_gb: float,
    max_minutes: float | None = None,
    on_rows: Any = None,
) -> RunReport:
    """Chạy đến hết clip hoặc hết giờ. Clip làm tiến trình con chết được cô lập và ghi lỗi."""
    log = out / CACHE_SCHEMA / "extractor-stderr.log"
    log.parent.mkdir(parents=True, exist_ok=True)

    def new_pool(size: int) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(size, initializer=_init_worker, initargs=(str(model), str(log)))

    started = last_report = time.monotonic()
    deadline = started + 60 * max_minutes if max_minutes else float("inf")
    queue = list(reversed(clips))
    done: list[Row] = []
    batch: list[Row] = []
    lowest = free_gb()
    low_since: float | None = None
    low_memory = False
    active: dict[Future[Row], Clip] = {}

    def collect(row: Row) -> None:
        done.append(row)
        batch.append(row)

    pool = new_pool(workers)
    try:
        while queue or active:
            now = time.monotonic()
            free = free_gb()
            lowest = min(lowest, free)
            low_since = (low_since or now) if free < min_free_gb else None
            if low_since is not None and now - low_since > LOW_MEMORY_SECONDS:
                low_memory = True
            stopping = now > deadline or low_memory
            if stopping and not active:
                break
            while queue and not stopping and low_since is None and len(active) < workers + 1:
                clip = queue.pop()
                active[pool.submit(extract_one, clip, video_root, out)] = clip
            finished, _ = wait(active, timeout=1.0, return_when=FIRST_COMPLETED)
            if not active:
                time.sleep(1.0)
            broken = False
            for future in finished:
                try:
                    collect(future.result())
                    del active[future]
                except BrokenProcessPool:
                    broken = True
            if broken:
                suspects = list(active.values())
                active.clear()
                pool.shutdown()
                for clip in suspects:
                    with new_pool(1) as single:
                        try:
                            collect(single.submit(extract_one, clip, video_root, out).result())
                        except BrokenProcessPool:
                            collect(error_row(clip, "worker_crash"))
                pool = new_pool(workers)
            if batch and now - last_report > 30:
                last_report = now
                if on_rows:
                    on_rows(batch)
                batch = []
                left = len(queue) + len(active)
                print(f"  xong {len(done)}, còn {left}, RAM trống {free:.1f} GB", flush=True)
    finally:
        pool.shutdown(cancel_futures=True)
        if batch and on_rows:
            on_rows(batch)
    return RunReport(done, len(queue), time.monotonic() - started, lowest, low_memory)


def save_rows(out: Path, rows: Iterable[Row]) -> None:
    grouped: dict[str, list[Row]] = {}
    for row in rows:
        grouped.setdefault(row["signer_partition"], []).append(row)
    for partition, items in grouped.items():
        path = manifest_path(out, partition)
        merged = read_manifest(path)
        merged.update((row["video_id"], row) for row in items)
        write_manifest(path, merged)


def pending_clips(
    clips: list[Clip], out: Path, retry_errors: bool = False
) -> tuple[list[Clip], int, int]:
    """(clip cần chạy, số cache hit, số lỗi cũ bỏ qua). Bổ sung manifest cho cache bị thiếu dòng."""
    manifests = {p: read_manifest(manifest_path(out, p)) for p in PARTITIONS}
    todo: list[Clip] = []
    recovered: list[Row] = []
    hits = skipped = 0
    for clip in clips:
        row = manifests[clip.signer_partition].get(clip.video_id)
        if row is not None and not same_key(row, clip):
            row = None
        path = cache_path(out, clip)
        try:
            read_cache_meta(path, clip.sha256)
            if row is None or row["status"] != "ok":
                recovered.append(ok_row(path, clip))
            hits += 1
        except CacheError:
            if row is not None and row["status"] == "error" and not retry_errors:
                skipped += 1
            else:
                todo.append(clip)
    save_rows(out, recovered)
    return todo, hits, skipped


# --- Lệnh ---------------------------------------------------------------------------------------


def summarize(rows: list[Row]) -> dict[str, Any]:
    ok = [row for row in rows if row["status"] == "ok"]
    frames = np.array([int(row["frames"]) for row in ok])
    total = int(frames.sum())
    summary: dict[str, Any] = {
        "clips": len(rows),
        "ok": len(ok),
        "errors": dict(Counter(r["error"].split(":")[0] for r in rows if r["status"] != "ok")),
        "frames": total,
        "hours": round(sum(int(r["duration_ms"]) for r in ok) / 3.6e6, 3),
        "npz_mb": round(sum(int(r["npz_bytes"]) for r in ok) / 1e6, 1),
        "timestamp_source": dict(Counter(r["timestamp_source"] for r in ok)),
    }
    if total:
        for name in RATE_COLUMNS:
            rate = np.array([float(row[name]) for row in ok])
            summary[name] = round(float((rate * frames).sum() / total), 4)
        summary["clips_no_hand"] = sum(float(row["any_hand_rate"]) == 0 for row in ok)
        ms = np.array([float(row["extract_ms"]) for row in ok]) / frames
        summary["ms_per_frame_median"] = round(float(np.median(ms)), 1)
        summary["ms_per_frame_p95"] = round(float(np.percentile(ms, 95)), 1)
    return summary


def benchmark_sample(clips: list[Clip], count: int) -> list[Clip]:
    """Mẫu cố định: 6 clip dài nhất, 6 clip 4K, còn lại chia đôi MP4/WebM."""
    pool = [clip for clip in clips if clip.signer_partition != "test"]
    chosen = sorted(pool, key=lambda c: (-c.duration, c.video_id))[:6]
    rng = random.Random(SEED)

    def take(candidates: list[Clip], number: int) -> None:
        rest = [clip for clip in candidates if clip not in chosen]
        chosen.extend(rng.sample(rest, min(number, len(rest))))

    take([clip for clip in pool if clip.width >= 3840], 6)
    remaining = max(0, count - len(chosen))
    webm = [clip for clip in pool if clip.relative_path.endswith(".webm")]
    take(webm, remaining // 2)
    take([clip for clip in pool if clip.relative_path.endswith(".mp4")], remaining - remaining // 2)
    return chosen


def command_benchmark(args: argparse.Namespace, clips: list[Clip], out: Path) -> int:
    sample = benchmark_sample(clips, args.count)
    target = out / f"_benchmark-w{args.workers}"
    shutil.rmtree(target, ignore_errors=True)
    before = free_gb()
    try:
        report = run_pool(
            sample,
            args.video_root,
            target,
            args.model,
            workers=args.workers,
            min_free_gb=args.min_free_gb,
        )
    finally:
        shutil.rmtree(target, ignore_errors=True)
    result = summarize(report.rows)
    speed = result["frames"] / report.seconds
    todo = sum(clip.frames for clip in clips)
    result |= {
        "workers": args.workers,
        "extensions": dict(Counter(Path(clip.relative_path).suffix for clip in sample)),
        "longest_s": round(max(clip.duration for clip in sample), 2),
        "wall_s": round(report.seconds, 1),
        "frames_per_s": round(speed, 1),
        "ram_free_before_gb": round(before, 1),
        "ram_used_peak_gb": round(before - report.min_free_gb, 1),
        "forecast_all_labelled_minutes": round(todo / speed / 60, 1) if speed else None,
    }
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0 if result["ok"] == len(sample) else 1


def command_run(args: argparse.Namespace, clips: list[Clip], out: Path) -> int:
    todo, hits, skipped = pending_clips(clips, out, args.retry_errors)
    print(f"chọn {len(clips)}: đã có {hits}, lỗi cũ bỏ qua {skipped}, cần chạy {len(todo)}")
    if not todo:
        return 1 if skipped else 0
    report = run_pool(
        todo,
        args.video_root,
        out,
        args.model,
        workers=args.workers,
        min_free_gb=args.min_free_gb,
        max_minutes=args.max_minutes,
        on_rows=lambda rows: save_rows(out, rows),
    )
    result = summarize(report.rows)
    result |= {
        "pending": report.pending,
        "wall_s": round(report.seconds, 1),
        "min_free_gb": round(report.min_free_gb, 1),
    }
    print(json.dumps(result, ensure_ascii=False))
    if report.low_memory:
        return 75
    if report.pending:
        return 3
    return 1 if skipped or result["errors"] else 0


def verify_one(clip: Clip, out: Path, row: Row | None) -> str:
    if row is None:
        return "missing_row"
    if row["status"] != "ok":
        return "extract_error"
    if not same_key(row, clip):
        return "stale_key"
    path = cache_path(out, clip)
    try:
        actual = ok_row(path, clip)
    except (OSError, CacheError):
        return "unreadable"
    if actual["npz_sha256"] != row["npz_sha256"]:
        return "npz_sha256_mismatch"
    return "ok" if actual == row and int(row["frames"]) == clip.frames else "stats_mismatch"


def command_verify(args: argparse.Namespace, clips: list[Clip], out: Path) -> int:
    failed = False
    for partition in PARTITIONS:
        group = [clip for clip in clips if clip.signer_partition == partition]
        if not group:
            continue
        rows = read_manifest(manifest_path(out, partition))
        counts = Counter(verify_one(clip, out, rows.get(clip.video_id)) for clip in group)
        for name, part in (("si447", False), ("excluded", True)):
            chosen = [
                rows[c.video_id]
                for c in group
                if (c.row_partition == "excluded") is part and c.video_id in rows
            ]
            if chosen:
                print(json.dumps({"partition": partition, "rows": name, **summarize(chosen)}))
        print(json.dumps({"partition": partition, "expected": len(group), "verify": dict(counts)}))
        failed |= counts["ok"] != len(group)
    return int(failed)


def parse(argv: list[str] | None) -> argparse.Namespace:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--inventory", type=Path, default=REPO / "manifests/viesign/inventory.csv")
    common.add_argument("--video-root", type=Path)
    common.add_argument("--out", type=Path, default=DEFAULT_OUT)
    common.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    common.add_argument("--workers", type=int, default=4)
    common.add_argument("--min-free-gb", type=float, default=5.0)
    chosen = argparse.ArgumentParser(add_help=False)
    chosen.add_argument("--partitions", default="", help="train,val,test theo thứ tự ưu tiên")
    chosen.add_argument("--rows", choices=("all", "si447", "excluded"), default="all")
    chosen.add_argument("--ids", help="danh sách id cách nhau dấu phẩy, hoặc @tệp mỗi dòng một id")
    chosen.add_argument("--allow-test", action="store_true")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("benchmark", parents=[common]).add_argument("--count", type=int, default=56)
    run = commands.add_parser("run", parents=[common, chosen])
    run.add_argument("--max-minutes", type=float)
    run.add_argument("--retry-errors", action="store_true")
    commands.add_parser("verify", parents=[common, chosen])
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers phải >= 1")
    if args.command != "benchmark" and bool(args.partitions) == bool(args.ids):
        parser.error("cần đúng một trong --partitions hoặc --ids")
    return args


def parse_ids(text: str) -> list[str]:
    if text.startswith("@"):
        text = Path(text[1:]).read_text(encoding="utf-8-sig")
    return [item for item in re.split(r"[\s,]+", text) if item]


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    args.video_root = args.video_root or find_video_root()
    out = check_out(args.out, args.video_root)
    clips = read_inventory(args.inventory)
    if args.command == "benchmark":
        load_model(args.model)
        return command_benchmark(args, clips, out)
    chosen = select_clips(
        clips,
        [item for item in args.partitions.split(",") if item],
        args.rows,
        parse_ids(args.ids) if args.ids else None,
        args.allow_test,
    )
    if args.command == "verify":
        return command_verify(args, chosen, out)
    load_model(args.model)  # sai hash thì dừng ngay, không để từng tiến trình con chết
    return command_run(args, chosen, out)


if __name__ == "__main__":
    sys.exit(main())
