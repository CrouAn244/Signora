"""Bộ khung tham chiếu ở staging ngoài Git: chọn clip, xuất ảnh, và trạng thái An duyệt.

<root>/<entry_id>/<set_version>/set.json, step-NN.frame.png (khung gốc), step-NN.stick.png

set_version tăng theo nhãn; chỉ bản mới nhất của nhãn được dùng. Phê duyệt gắn với digest nên đổi
bất kỳ ảnh hay mốc nào cũng làm mất hiệu lực. Không lưu signer hay toạ độ landmark ở đây.
"""

import csv
import hashlib
import json
import os
import shutil
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, Self
from uuid import uuid4

import numpy as np
from pydantic import Field, model_validator

from ml.data.guards import LeakageError
from ml.data.manifests import Manifest
from ml.data.viesign import INVENTORY, REPO, Catalog, Clip
from ml.illustrations.steps import (
    MAX_STEPS,
    MIN_STEPS,
    StepError,
    StepPlan,
    check_frames,
    plan_steps,
)
from ml.illustrations.stickman import Image, draw_stickman
from signora.contracts.bundle import Label
from signora.contracts.sequence import Strict
from signora.keypoints import CACHE_SCHEMA, CachedClip, CacheError, read_cache

DEFAULT_ROOT = Path("D:/signora-derived/illustration-refs")
DEFAULT_CACHE = Path("D:/signora-derived/keypoints")
VIDEO_SUBDIR = Path("data/VieSign10K/VieSign10K/video_raw")
SHA256 = r"^[0-9a-f]{64}$"
PARTITIONS = ("train", "val")
DECODED = ("expected_stop", "unverified_stop")
CLEAR_RATE = 0.8  # clip thấy rõ tay ít hơn mức này xếp sau và được đánh dấu khi duyệt
GOOD_HAND_PX = 40.0

Status = Literal["pending", "approved", "rejected"]


class RefError(ValueError):
    """Staging thiếu, hỏng hoặc không khớp nội dung đã duyệt."""


# --- chọn clip ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Source:
    """Clip được phép làm tham chiếu."""

    clip: Clip
    flags: frozenset[str]


def read_flags(inventory: Path = INVENTORY) -> dict[str, frozenset[str]]:
    """Cờ nghi vấn của SN-003 theo video_id; clip decode lỗi mang cờ decode_failed."""
    with inventory.open(encoding="utf-8-sig", newline="") as handle:
        return {
            row["video_id"]: frozenset(json.loads(row["flags"]))
            | (frozenset() if row["decode_status"] in DECODED else {"decode_failed"})
            for row in csv.DictReader(handle)
        }


class SourceGate:
    """Chặn clip có thể chứa người của SI447-test, tra theo danh mục canonical."""

    def __init__(self, catalog: Catalog, flags: Mapping[str, frozenset[str]]) -> None:
        self._catalog, self._flags = catalog, flags
        self._blocked = {c.sha256 for c in catalog.values() if c.signer_partition not in PARTITIONS}

    def check(self, video_id: str) -> Clip:
        clip = self._catalog.get(video_id)
        if clip is None or not clip.label:
            raise LeakageError(f"{video_id}: không có trong danh mục có nhãn")
        if clip.signer_partition not in PARTITIONS:
            raise LeakageError(f"{video_id}: signer thuộc SI447-test hoặc chưa được gán")
        flags = self._flags.get(video_id, frozenset({"decode_failed"}))
        # test_signer_link: SN-003 thấy hình gần giống clip của signer test.
        if "test_signer_link" in flags or clip.sha256 in self._blocked:
            raise LeakageError(f"{video_id}: trùng hoặc gần giống clip của signer bị chặn")
        if "decode_failed" in flags:
            raise LeakageError(f"{video_id}: decode chưa đạt")
        return clip


def candidates(manifest: Manifest, gate: SourceGate) -> dict[int, list[Clip]]:
    """label_id -> clip được phép, từ train/val của app-demo."""
    found: dict[int, list[Clip]] = {label.label_id: [] for label in manifest.labels}
    for row in manifest.rows("train") + manifest.rows("val"):
        assert row.label_id is not None
        try:
            clip = gate.check(row.video_id)
        except LeakageError:
            continue
        if (clip.sha256, clip.label) != (row.sha256, row.source_label):
            raise LeakageError(f"{row.video_id}: manifest lệch danh mục canonical")
        found[row.label_id].append(clip)
    return found


def cache_file(cache: Path, clip: Clip) -> Path:
    return cache / CACHE_SCHEMA / clip.signer_partition / f"{clip.video_id}.npz"


def extraction_errors(cache: Path) -> set[str]:
    """Clip mà scripts/extract_batch.py đã thử và báo lỗi: không chờ cache nữa."""
    broken: set[str] = set()
    for partition in PARTITIONS:
        path = cache / CACHE_SCHEMA / f"manifest-{partition}.csv"
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as handle:
                broken |= {r["video_id"] for r in csv.DictReader(handle) if r["status"] == "error"}
    return broken


def load_keypoints(cache: Path, clip: Clip) -> CachedClip:
    return read_cache(cache_file(cache, clip), clip.sha256)


@dataclass(frozen=True, slots=True)
class Choice:
    clip: Clip
    plan: StepPlan
    score: float


def rank_clips(clips: Iterable[Clip], cache: Path) -> tuple[list[Choice], list[str]]:
    """(clip dùng được theo điểm giảm dần, ID chưa có cache). Điểm: tay rõ, mặt thấy, tay đủ to."""
    choices, missing = [], []
    for clip in clips:
        try:
            cached = load_keypoints(cache, clip)
            plan = plan_steps(cached.arrays())
        except CacheError:
            missing.append(clip.video_id)
            continue
        except StepError:
            continue
        face = np.isfinite(cached.raw["face"]).all(axis=(1, 2))[plan.usable].mean()
        score = (
            0.6 * plan.clear_rate
            + 0.2 * float(face)
            + 0.2 * min(plan.hand_px / GOOD_HAND_PX, 1.0)
            - (0.3 if plan.static else 0.0)
        )
        choices.append(Choice(clip, plan, round(score, 3)))
    choices.sort(key=lambda c: (c.plan.clear_rate < CLEAR_RATE, -c.score, c.clip.video_id))
    return choices, missing


# --- bộ ở staging -------------------------------------------------------------------------------


class RefStep(Strict):
    step_index: int = Field(ge=1)
    frame_index: int = Field(ge=0)
    t_ms: int = Field(ge=0)
    frame_sha256: str = Field(pattern=SHA256)
    stick_sha256: str = Field(pattern=SHA256)

    @property
    def frame_name(self) -> str:
        return f"step-{self.step_index:02d}.frame.png"

    @property
    def stick_name(self) -> str:
        return f"step-{self.step_index:02d}.stick.png"


class RefSet(Strict):
    format: Literal["illustration-refs-v1"] = "illustration-refs-v1"
    label_id: int = Field(ge=0)
    source_label: str
    label_vi: str
    entry_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    set_version: str = Field(pattern=r"^v[1-9][0-9]*$")
    video_file: str
    source_sha256: str = Field(pattern=SHA256)
    extractor_version: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    static: bool
    clear_rate: float
    alternatives: list[str]  # clip khác của cùng nhãn, tốt nhất trước
    steps: list[RefStep] = Field(min_length=MIN_STEPS, max_length=MAX_STEPS)
    created_at: datetime
    status: Status = "pending"
    reviewer: str | None = None
    reviewed_at: datetime | None = None
    note: str = ""
    approved_digest: str | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if [s.step_index for s in self.steps] != list(range(1, len(self.steps) + 1)):
            raise ValueError("bước thiếu hoặc sai thứ tự")
        if any(b.t_ms <= a.t_ms for a, b in zip(self.steps, self.steps[1:], strict=False)):
            raise ValueError("mốc thời gian phải tăng")
        if (self.status == "approved") != (self.approved_digest is not None):
            raise ValueError("trạng thái duyệt lệch digest")
        return self

    @property
    def warnings(self) -> list[str]:
        """Điều người duyệt cần để ý trước."""
        found = []
        if self.static:
            found.append("clip gần như tĩnh")
        if self.clear_rate < CLEAR_RATE:
            found.append(f"chỉ {self.clear_rate:.0%} thời gian thấy rõ tay")
        return found

    @property
    def number(self) -> int:
        return int(self.set_version[1:])

    @property
    def digest(self) -> str:
        """Hash của đúng những gì người duyệt đã xem."""
        content = [
            [self.label_id, self.entry_id, self.set_version, self.source_sha256],
            [
                [s.step_index, s.frame_index, s.t_ms, s.frame_sha256, s.stick_sha256]
                for s in self.steps
            ],
        ]
        return hashlib.sha256(json.dumps(content).encode()).hexdigest()

    @property
    def is_approved(self) -> bool:
        return self.status == "approved" and self.approved_digest == self.digest


def read_frames(
    video: Path, clip: Clip, indexes: Collection[int], size: tuple[int, int]
) -> list[Image]:
    """Đọc tuần tự như lúc trích keypoint, vì tua theo chỉ số không chắc trúng đúng frame."""
    import cv2

    with video.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != clip.sha256:
            raise RefError(f"{clip.video_id}: tệp video sai hash")
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    wanted = sorted(indexes)
    frames: list[Image] = []
    try:
        for i in range(wanted[-1] + 1):
            if not capture.grab():
                raise RefError(f"{clip.video_id}: video ngắn hơn cache")
            if i in wanted:
                ok, frame = capture.retrieve()
                if not ok or (frame.shape[1], frame.shape[0]) != size:
                    raise RefError(f"{clip.video_id}: frame hỏng hoặc sai khổ")
                frames.append(frame)
    finally:
        capture.release()
    return frames


def _png(image: Image) -> bytes:
    import cv2

    ok, data = cv2.imencode(".png", image)  # không mất nét, không có metadata
    if not ok:
        raise RefError("không mã hoá được PNG")
    return bytes(data.tobytes())


@dataclass(slots=True)
class RefStore:
    root: Path = DEFAULT_ROOT

    def __post_init__(self) -> None:
        root = self.root.resolve()
        if root.is_relative_to(REPO) or any((p / ".git").exists() for p in (root, *root.parents)):
            raise RefError(f"{root} nằm trong repo Git")
        if any(p.name.lower() == "data" for p in (root, *root.parents)):
            raise RefError("không ghi vào data/")
        self.root = root

    def directory(self, item: RefSet) -> Path:
        return self.root / item.entry_id / item.set_version

    def all(self) -> list[RefSet]:
        found = []
        for path in sorted(self.root.glob("*/v*/set.json")):
            item = _load(path)
            if self.directory(item) != path.parent:
                raise RefError(f"{path.parent.name}: set.json nằm sai thư mục")
            found.append(item)
        return found

    def current(self) -> dict[int, RefSet]:
        """Bản mới nhất của mỗi nhãn; các bản trước không còn được dùng dù đã duyệt."""
        latest: dict[int, RefSet] = {}
        for item in self.all():
            other = latest.get(item.label_id)
            if other is None or item.number > other.number:
                latest[item.label_id] = item
        return latest

    def export(
        self,
        label: Label,
        clip: Clip,
        cached: CachedClip,
        video: Path,
        frames: Sequence[int],
        *,
        static: bool = False,
        clear_rate: float = 0.0,
        alternatives: Sequence[str] = (),
    ) -> RefSet:
        """Tạo bản mới ở trạng thái chờ duyệt."""
        if clip.label != label.source_label:
            raise RefError(f"{clip.video_id} không thuộc nhãn {label.label_vi}")
        arrays = cached.arrays()
        chosen = check_frames(frames, arrays)
        size = (arrays.width, arrays.height)
        pictures = read_frames(video, clip, chosen, size)
        earlier = [item.number for item in self.all() if item.label_id == label.label_id]
        temporary = self.root / f".tmp-{uuid4().hex}"
        temporary.mkdir(parents=True)
        try:
            steps = []
            for number, (index, picture) in enumerate(zip(chosen, pictures, strict=True), 1):
                raw = {name: block[index] for name, block in cached.raw.items()}
                frame, stick = _png(picture), _png(draw_stickman(raw, *size))
                step = RefStep(
                    step_index=number,
                    frame_index=index,
                    t_ms=int(arrays.t_ms[index]),
                    frame_sha256=hashlib.sha256(frame).hexdigest(),
                    stick_sha256=hashlib.sha256(stick).hexdigest(),
                )
                (temporary / step.frame_name).write_bytes(frame)
                (temporary / step.stick_name).write_bytes(stick)
                steps.append(step)
            item = RefSet(
                label_id=label.label_id,
                source_label=label.source_label,
                label_vi=label.label_vi,
                entry_id=clip.video_id,
                set_version=f"v{max(earlier, default=0) + 1}",
                video_file=clip.relative_path,
                source_sha256=clip.sha256,
                extractor_version=cached.meta["extractor_version"],
                width=size[0],
                height=size[1],
                static=static,
                clear_rate=round(clear_rate, 3),
                alternatives=[i for i in alternatives if i != clip.video_id],
                steps=steps,
                created_at=datetime.now().astimezone(),
            )
            (temporary / "set.json").write_bytes(_dump(item))
            self.directory(item).parent.mkdir(exist_ok=True)
            temporary.rename(self.directory(item))
        finally:
            shutil.rmtree(temporary, ignore_errors=True)
        return item

    def images(self, item: RefSet, step: RefStep) -> tuple[bytes, bytes]:
        """(khung gốc, hình que), đã đối chiếu hash."""
        result = []
        for name, digest in (
            (step.frame_name, step.frame_sha256),
            (step.stick_name, step.stick_sha256),
        ):
            try:
                data = (self.directory(item) / name).read_bytes()
            except OSError as error:
                raise RefError(f"{item.entry_id}: thiếu {name}") from error
            if hashlib.sha256(data).hexdigest() != digest:
                raise RefError(f"{item.entry_id}: {name} sai hash")
            result.append(data)
        return result[0], result[1]

    def review(self, item: RefSet, approve: bool, reviewer: str, note: str = "") -> RefSet:
        """item phải là đúng bản người duyệt đang xem; tệp đã đổi thì từ chối."""
        if not reviewer.strip():
            raise RefError("thiếu tên người duyệt")
        latest = self.current().get(item.label_id)
        if latest is None or latest.digest != item.digest:
            raise RefError("bộ đã được thay bằng bản mới, mở lại để duyệt")
        for step in item.steps:
            self.images(item, step)
        reviewed = RefSet.model_validate(
            item.model_dump()
            | {
                "status": "approved" if approve else "rejected",
                "reviewer": reviewer.strip(),
                "reviewed_at": datetime.now().astimezone(),
                "note": note.strip(),
                "approved_digest": item.digest if approve else None,
            }
        )
        path = self.directory(item) / "set.json"
        partial = path.with_name(f".{uuid4().hex}.tmp")
        partial.write_bytes(_dump(reviewed))
        os.replace(partial, path)
        return reviewed


def _dump(item: RefSet) -> bytes:
    return (item.model_dump_json(indent=1) + "\n").encode("utf-8")


def _load(path: Path) -> RefSet:
    try:
        return RefSet.model_validate_json(path.read_bytes())
    except (OSError, ValueError) as error:
        raise RefError(
            f"không đọc được {path.parent.parent.name}/{path.parent.name}/set.json"
        ) from error


def find_video_root(start: Path = REPO) -> Path:
    for parent in (start, *start.parents):
        if (parent / VIDEO_SUBDIR).is_dir():
            return parent / VIDEO_SUBDIR
    raise RefError("không thấy data/VieSign10K; dùng --video-root")


# --- một nhãn, dùng chung cho CLI và cửa sổ duyệt ------------------------------------------------


@dataclass(slots=True)
class Workshop:
    """Mọi thứ cần để (chọn lại) khung cho một nhãn."""

    store: RefStore
    labels: dict[int, Label]
    clips: dict[int, list[Clip]]
    gate: SourceGate
    cache: Path
    video_root: Path

    @classmethod
    def open(cls, root: Path, cache: Path, video_root: Path | None = None) -> Self:
        from ml.data.manifests import load_manifest
        from ml.data.viesign import default_catalog

        manifest = load_manifest("app-demo")
        gate = SourceGate(default_catalog(), read_flags())
        return cls(
            RefStore(root),
            {label.label_id: label for label in manifest.labels},
            candidates(manifest, gate),
            gate,
            cache,
            video_root or find_video_root(),
        )

    def rebuild(self, item: RefSet, video_id: str, frames: Sequence[int] | None = None) -> RefSet:
        """Bản mới cho cùng nhãn với clip khác hoặc mốc khác."""
        clip = self.gate.check(video_id)
        cached = load_keypoints(self.cache, clip)
        try:
            plan = plan_steps(cached.arrays())
        except StepError:
            if frames is None:
                raise
            plan = None  # clip khó, người duyệt tự đặt mốc
        chosen = frames if frames is not None or plan is None else plan.frames
        assert chosen is not None
        return self.store.export(
            self.labels[item.label_id],
            clip,
            cached,
            self.video_root / clip.relative_path,
            chosen,
            static=plan is not None and plan.static,
            clear_rate=plan.clear_rate if plan else 0.0,
            alternatives=[item.entry_id, *item.alternatives],
        )

    def build(self, label_id: int) -> tuple[str, RefSet | None]:
        """Kết quả tự chọn: ok, no_source, missing_cache, no_clear_clip."""
        broken = extraction_errors(self.cache)
        clips = [clip for clip in self.clips[label_id] if clip.video_id not in broken]
        if not clips:
            return "no_source", None
        # Chờ đủ cache của mọi clip: chọn sớm thì lần chạy sau có thể ra clip khác.
        if any(not cache_file(self.cache, clip).is_file() for clip in clips):
            return "missing_cache", None
        ranked, missing = rank_clips(clips, self.cache)
        if missing:
            return "missing_cache", None
        if not ranked:
            return "no_clear_clip", None
        best = ranked[0]
        item = self.store.export(
            self.labels[label_id],
            best.clip,
            load_keypoints(self.cache, best.clip),
            self.video_root / best.clip.relative_path,
            best.plan.frames,
            static=best.plan.static,
            clear_rate=best.plan.clear_rate,
            alternatives=[choice.clip.video_id for choice in ranked],
        )
        return "ok", item
