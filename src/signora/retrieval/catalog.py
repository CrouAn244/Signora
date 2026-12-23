"""Danh mục tra cứu: mỗi clip có nhãn của VieSign là một entry, đọc từ inventory của SN-003."""

import csv
import hashlib
import io
import json
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import astuple, dataclass

# Nguyên văn mục 9 docs/data/viesign-audit.md (Q11). Inventory không có URL nguồn theo clip.
ATTRIBUTION = "VieSign-10K (Zenodo record 23610105); nguồn video gốc: YouTube và QIPEDC"
RIGHTS_STATUS = "chưa xác minh từng clip, chỉ demo học tập local"

MAX_VARIANTS = 6
_FILE_NAME = re.compile(r"([A-Za-z0-9_-]{1,64})\.(mp4|webm)")
_VARIANT = re.compile(r"\d([BNT])$")
# Hai trạng thái đọc được video theo quyết định 1 của báo cáo audit.
_DECODED = frozenset({"expected_stop", "unverified_stop"})


class CatalogError(ValueError):
    pass


@dataclass(frozen=True, slots=True, order=True)
class Clip:
    entry_id: str
    file_name: str
    size_bytes: int
    sha256: str
    decode_ok: bool

    def __post_init__(self) -> None:
        match = _FILE_NAME.fullmatch(self.file_name)
        if match is None or match[1] != self.entry_id:
            raise CatalogError(f"tên tệp không hợp lệ: {self.entry_id}")
        if not re.fullmatch(r"[0-9a-f]{64}", self.sha256) or self.size_bytes <= 0:
            raise CatalogError(f"sha256 hoặc kích thước sai: {self.entry_id}")

    @property
    def variant_code(self) -> str | None:
        """Hậu tố B/N/T trong ID nguồn. Nguồn không giải thích nên không suy ra vùng miền."""
        match = _VARIANT.search(self.entry_id)
        return match[1] if match else None


@dataclass(frozen=True, slots=True)
class CatalogLabel:
    label_id: int
    source: str  # nhãn nguồn, ví dụ tự_tin
    clips: tuple[Clip, ...]

    @property
    def label_vi(self) -> str:
        return self.source.replace("_", " ")


@dataclass(frozen=True, slots=True)
class Catalog:
    version: str
    labels: tuple[CatalogLabel, ...]

    @property
    def clips(self) -> dict[str, Clip]:
        return {clip.entry_id: clip for label in self.labels for clip in label.clips}


def build_catalog(clips: Iterable[tuple[str, Clip]]) -> Catalog:
    """label_id là thứ tự nhãn đã sắp xếp, nên cùng nội dung luôn ra cùng danh mục và version."""
    grouped: dict[str, list[Clip]] = defaultdict(list)
    seen: set[str] = set()
    for source, clip in clips:
        if not source.replace("_", " ").strip():
            raise CatalogError(f"nhãn rỗng: {clip.entry_id}")
        if clip.entry_id in seen:
            raise CatalogError(f"trùng entry_id: {clip.entry_id}")
        seen.add(clip.entry_id)
        grouped[source].append(clip)
    if not grouped:
        raise CatalogError("danh mục rỗng")
    labels = tuple(
        CatalogLabel(index, source, tuple(sorted(grouped[source])))
        for index, source in enumerate(sorted(grouped))
    )
    content = [
        [ATTRIBUTION, RIGHTS_STATUS],
        [[label.source, [astuple(clip) for clip in label.clips]] for label in labels],
    ]
    payload = json.dumps(content, ensure_ascii=False, separators=(",", ":")).encode()
    return Catalog(f"viesign-{hashlib.sha256(payload).hexdigest()[:16]}", labels)


def read_inventory(data: bytes) -> Catalog:
    """Chỉ lấy dòng có nhãn; 2.889 video không nhãn không vào danh mục."""
    rows = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    return build_catalog(
        (
            row["meaning"],
            Clip(
                row["video_id"],
                row["relative_path"],
                int(row["size_bytes"]),
                row["sha256"],
                row["decode_status"] in _DECODED,
            ),
        )
        for row in rows
        if row["metadata_status"] == "labelled"
    )


def select_clips(
    clips: Sequence[Clip],
    *,
    available: Callable[[Clip], bool],
    preferred: Callable[[Clip], bool] = lambda _: False,
    limit: int = MAX_VARIANTS,
) -> list[Clip]:
    """Chọn tối đa limit clip khác nội dung, thứ tự cố định.

    Có bộ minh hoạ trước, rồi clip phát được, rồi luân phiên hậu tố B/N/T/không hậu tố để mỗi
    nhóm biến thể đều có mặt; trong nhóm xếp theo entry_id.
    """
    turn: dict[str | None, int] = defaultdict(int)
    keyed = []
    seen: set[str] = set()
    for clip in sorted(clips, key=lambda c: (not preferred(c), not available(c), c.entry_id)):
        if clip.sha256 in seen:
            continue
        seen.add(clip.sha256)
        code = clip.variant_code
        rank = (not preferred(clip), not available(clip), turn[code], code or "~", clip.entry_id)
        turn[code] += 1
        keyed.append((rank, clip))
    return [clip for _, clip in sorted(keyed)][:limit]
