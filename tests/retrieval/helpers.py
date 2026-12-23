"""Danh mục và bản giả tổng hợp cho test tra cứu. Không có video thật."""

import hashlib
from collections.abc import Callable, Sequence
from itertools import pairwise
from pathlib import Path

from signora.contracts.lookup import LookupRequest, LookupResponse, Match, UnsupportedPart
from signora.retrieval.catalog import Catalog, Clip, build_catalog
from signora.retrieval.service import HybridLookup

LABELS = (  # noqa: SIM905
    "tự_tin không_muốn không_khí học_sinh học đi_học tìm_hiểu tim phở phở_bò ngày năm "
    "tàu_hoả tàu_hỏa thủy_điện 1 5 10_000 1000 ngày_quốc_tế_phụ_nữ_8_3 thừa_thiên_\u2013_huế ti-vi "
    "bác_sĩ môn_mĩ_thuật bà mẹ quý mệt_mỏi buồn"
).split()


def clip(entry_id: str, *, content: bytes | None = None, suffix: str = "mp4") -> Clip:
    data = content if content is not None else f"clip giả {entry_id}".encode()
    return Clip(entry_id, f"{entry_id}.{suffix}", len(data), hashlib.sha256(data).hexdigest(), True)


def make_catalog(labels: Sequence[str] = LABELS) -> Catalog:
    return build_catalog((label, clip(f"W{i:04d}B")) for i, label in enumerate(labels))


def write_media(root: Path, catalog: Catalog) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for item in catalog.clips.values():
        (root / item.file_name).write_bytes(f"clip giả {item.entry_id}".encode())


class FakeSemantic:
    """Trả điểm theo bảng {văn bản: {nhãn: cosine}}; ghi lại truy vấn đã nhận."""

    def __init__(self, catalog: Catalog, table: dict[str, dict[str, float]]) -> None:
        self._ids = {label.label_vi: label.label_id for label in catalog.labels}
        self._table = table
        self.seen: list[str] = []
        self.error: Exception | None = None

    def search(self, texts: Sequence[str], limit: int) -> list[list[tuple[int, float]]]:
        self.seen += texts
        if self.error:
            raise self.error
        rows = [self._table.get(text, {}) for text in texts]
        return [
            sorted(((self._ids[k], v) for k, v in row.items()), key=lambda x: -x[1])[:limit]
            for row in rows
        ]


Ask = Callable[..., LookupResponse]


def ask(text: str, service: HybridLookup | None = None, top_k: int = 5) -> LookupResponse:
    service = service or HybridLookup(make_catalog())
    response = service.lookup(LookupRequest(text=text, top_k=top_k))
    check_invariants(text, response)
    return response


def check_invariants(text: str, response: LookupResponse) -> None:
    """Đúng với MỌI phản hồi: offset khớp văn bản gốc, không chồng nhau, không rơi từ nào."""
    assert response.text == text
    parts: list[Match | UnsupportedPart] = [*response.matches, *response.unsupported_parts]
    assert all(text[p.start : p.end] == p.text for p in parts)
    solid = sorted(
        (p.start, p.end)
        for p in parts
        if isinstance(p, UnsupportedPart) or not p.needs_confirmation
    )
    assert all(a[1] <= b[0] for a, b in pairwise(solid))
    covered = {i for start, end in solid for i in range(start, end)}
    lost = [text[i] for i in range(len(text)) if text[i].isalnum() and i not in covered]
    assert not lost, f"từ bị bỏ ngầm: {lost}"
    for match in response.matches:
        if match.needs_confirmation:
            assert any(
                p.start < match.end and match.start < p.end for p in response.unsupported_parts
            ), "ứng viên phải nằm trên đoạn chưa hỗ trợ"
