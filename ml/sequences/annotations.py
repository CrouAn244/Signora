"""Mốc ký hiệu/nghỉ của video tự quay. Không phụ thuộc UI hay gói signora.

Một clip chiếm một hoặc nhiều dòng CSV; clip không có ký hiệu nào vẫn có một dòng với mốc trống,
để phân biệt "đã xem, không có gì" với "chưa gán". Mốc là vị trí trong video (ms), không phải giờ.
"""

import csv
import hashlib
import os
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

SPLITS = ("val", "test")
COLUMNS = (
    "clip_id",
    "person",
    "session",
    "split",
    "annotator",
    "index",
    "start_ms",
    "end_ms",
)


class AnnotationError(ValueError):
    """Mốc hoặc thông tin clip không hợp lệ."""


@dataclass(frozen=True, slots=True, order=True)
class Mark:
    start_ms: int
    end_ms: int

    def __post_init__(self) -> None:
        if not 0 <= self.start_ms < self.end_ms:
            raise AnnotationError("mốc kết thúc phải sau mốc bắt đầu")


@dataclass(frozen=True, slots=True)
class ClipInfo:
    clip_id: str
    person: str  # mã người quay, không ghi tên thật
    session: str
    split: str
    annotator: str

    def __post_init__(self) -> None:
        for name in ("clip_id", "person", "session", "annotator"):
            if not getattr(self, name).strip():
                raise AnnotationError(f"thiếu {name}")
        if self.split not in SPLITS:
            raise AnnotationError(f"split phải là một trong {SPLITS}")


@dataclass
class Annotation:
    """Các mốc của một clip, luôn theo thứ tự và không chồng nhau."""

    info: ClipInfo
    marks: list[Mark] = field(default_factory=list)

    def add(self, start_ms: int, end_ms: int) -> Mark:
        mark = Mark(start_ms, end_ms)
        self._check(mark, self.marks)
        self.marks = sorted([*self.marks, mark])
        return mark

    def edit(self, index: int, start_ms: int, end_ms: int) -> Mark:
        mark = Mark(start_ms, end_ms)
        rest = [m for i, m in enumerate(self.marks) if i != index]
        if len(rest) == len(self.marks):
            raise AnnotationError("không có mốc này")
        self._check(mark, rest)
        self.marks = sorted([*rest, mark])
        return mark

    def delete(self, index: int) -> None:
        del self.marks[index]

    @staticmethod
    def _check(mark: Mark, others: Iterable[Mark]) -> None:
        if any(mark.start_ms < o.end_ms and o.start_ms < mark.end_ms for o in others):
            raise AnnotationError("mốc chồng lên một ký hiệu đã gán")


class Marker:
    """Trạng thái đánh dấu: bấm bắt đầu rồi bấm kết thúc. Bấm sai không mất mốc bắt đầu."""

    def __init__(self, annotation: Annotation) -> None:
        self.annotation = annotation
        self.pending_ms: int | None = None

    def start(self, at_ms: int) -> None:
        if any(mark.start_ms <= at_ms < mark.end_ms for mark in self.annotation.marks):
            raise AnnotationError("vị trí này nằm trong một ký hiệu đã gán")
        self.pending_ms = at_ms

    def end(self, at_ms: int) -> Mark:
        if self.pending_ms is None:
            raise AnnotationError("chưa có mốc bắt đầu")
        mark = self.annotation.add(self.pending_ms, at_ms)
        self.pending_ms = None
        return mark


Key = tuple[str, str]  # (clip_id, annotator): hai người gán cùng clip để đo độ lệch


def read_annotations(path: Path) -> dict[Key, Annotation]:
    if not path.exists():
        return {}
    found: dict[Key, Annotation] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise AnnotationError(f"{path.name}: sai cột")
        for row in reader:
            info = ClipInfo(
                row["clip_id"], row["person"], row["session"], row["split"], row["annotator"]
            )
            item = found.setdefault((info.clip_id, info.annotator), Annotation(info))
            if item.info != info:
                raise AnnotationError(f"{info.clip_id}: thông tin clip không nhất quán")
            if row["start_ms"]:
                item.add(int(row["start_ms"]), int(row["end_ms"]))
    check_split(item.info for item in found.values())
    return found


def clips_of_split(path: Path, split: str) -> dict[str, Annotation]:
    """clip_id -> bản gán của một split. Clip còn hai bản gán là lỗi, không tự chọn."""
    chosen = [item for item in read_annotations(path).values() if item.info.split == split]
    by_clip = {item.info.clip_id: item for item in chosen}
    if len(by_clip) != len(chosen):
        raise AnnotationError("một clip có nhiều người gán: chọn một bản gán trước khi chấm")
    return by_clip


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def recordings_lock(marks: Path, videos: Path, split: str) -> dict[str, str | int]:
    """Hash tệp mốc và đúng các video của một split, kèm mẫu số. Không có mã clip hay người."""
    clips = clips_of_split(marks, split)
    if not clips:
        raise AnnotationError(f"{marks.name} không có clip nào ở {split}")
    listed = "".join(f"{name}\0{file_sha256(videos / name)}\n" for name in sorted(clips))
    return {
        "marks_sha256": file_sha256(marks),
        "videos_sha256": hashlib.sha256(listed.encode("utf-8")).hexdigest(),
        "clips": len(clips),
        "people": len({item.info.person for item in clips.values()}),
        "signs": sum(len(item.marks) for item in clips.values()),
    }


def check_split(infos: Iterable[ClipInfo]) -> None:
    """Một buổi quay của một người, và một clip, chỉ nằm ở một split."""
    seen: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for info in infos:
        seen["buổi", info.person, info.session].add(info.split)
        seen["clip", info.clip_id].add(info.split)
    for key, splits in seen.items():
        if len(splits) > 1:
            raise AnnotationError(f"{' '.join(key)} nằm ở cả val và test")


def save_annotation(path: Path, annotation: Annotation) -> None:
    """Thay toàn bộ dòng của (clip, người gán) này, giữ nguyên phần còn lại; lưu lại không nhân
    bản. Ghi qua tệp tạm nên lỗi giữa chừng không làm hỏng tệp cũ."""
    everything = read_annotations(path)
    info = replace(annotation.info)
    everything[info.clip_id, info.annotator] = Annotation(info, sorted(annotation.marks))
    check_split(item.info for item in everything.values())
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(COLUMNS)
        for _, item in sorted(everything.items()):
            head = (
                item.info.clip_id,
                item.info.person,
                item.info.session,
                item.info.split,
                item.info.annotator,
            )
            if not item.marks:
                writer.writerow((*head, "", "", ""))
            for index, mark in enumerate(item.marks):
                writer.writerow((*head, index, mark.start_ms, mark.end_ms))
    os.replace(temporary, path)
