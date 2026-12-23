"""Route tra cứu, clip và ảnh minh hoạ.

Ghép vào API: `backend = LazyBackend(LookupConfig(...))`, rồi
`create_app(..., routers=[create_lookup_router(backend)], checks={"lookup": backend.problem})`.
"""

import logging
import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import psycopg
from fastapi import APIRouter, Response
from fastapi import Path as PathParam
from fastapi.responses import FileResponse

from services.api.errors import ApiFailure
from services.api.illustrations import IllustrationLibrary
from signora.contracts.interfaces import LookupService
from signora.contracts.lookup import IllustrationSet, LookupRequest, LookupResponse
from signora.contracts.results import ErrorCode
from signora.retrieval.catalog import Catalog, CatalogError, Clip
from signora.retrieval.embedding import E5_SMALL, Encoder, ModelUnavailable
from signora.retrieval.service import HybridLookup, SemanticStatus, SemanticUnavailable
from signora.retrieval.store import PgVectorIndex, load_catalog

logger = logging.getLogger("signora.api.lookup")

_CONTENT_TYPES = {".mp4": "video/mp4", ".webm": "video/webm"}
_RETRY_AFTER_S = 5.0


class MediaLibrary:
    """Clip có trong danh mục và nằm thật trong media root (volume chỉ đọc).

    Quét thư mục một lần khi nạp: tra cứu không phải stat từng clip. Thêm clip thì khởi động lại.
    """

    def __init__(self, root: Path | None, clips: Mapping[str, Clip]) -> None:
        self._root = root.resolve() if root is not None else None
        self._clips = clips
        self._present: set[str] = set()
        if self._root is not None and self._root.is_dir():
            sizes = {
                item.name: item.stat(follow_symlinks=False).st_size
                for item in os.scandir(self._root)
                if item.is_file(follow_symlinks=False)
            }
            self._present = {
                clip.entry_id
                for clip in clips.values()
                if clip.decode_ok and sizes.get(clip.file_name) == clip.size_bytes
            }

    def __len__(self) -> int:
        return len(self._present)

    def video_url(self, clip: Clip) -> str | None:
        return f"/v1/media/{clip.entry_id}" if clip.entry_id in self._present else None

    def open(self, entry_id: str) -> tuple[Path, os.stat_result, str] | None:
        """entry_id chỉ dùng để tra bảng, không ghép vào đường dẫn; tên tệp lấy từ danh mục."""
        clip = self._clips.get(entry_id)
        if clip is None or self._root is None or entry_id not in self._present:
            return None
        path = self._root / clip.file_name
        try:
            # Tệp có thể đã bị thay bằng liên kết hoặc nội dung khác sau lúc quét.
            if path.resolve(strict=True) != path or not path.is_file():
                return None
            info = path.stat(follow_symlinks=False)
        except OSError:
            return None
        if info.st_size != clip.size_bytes:
            return None
        return path, info, _CONTENT_TYPES[path.suffix]


@dataclass(frozen=True, slots=True)
class LookupBackend:
    service: LookupService
    media: MediaLibrary
    illustrations: IllustrationLibrary
    semantic_status: Callable[[], SemanticStatus]
    catalog: Catalog


class _Resolver:
    def __init__(self, media: MediaLibrary, illustrations: IllustrationLibrary) -> None:
        self._media = media
        self._illustrations = illustrations

    def video_url(self, clip: Clip) -> str | None:
        return self._media.video_url(clip)

    def illustrations(self, clip: Clip) -> IllustrationSet | None:
        return self._illustrations.for_clip(clip)


@dataclass(frozen=True, slots=True)
class LookupConfig:
    database_url: str
    media_dir: Path | None = None
    model_dir: Path | None = None  # thư mục chứa các model đã tải, ví dụ D:/signora-derived/models
    illustration_dir: Path | None = None


def build_backend(config: LookupConfig) -> LookupBackend:
    """Ném CatalogError hoặc psycopg.Error khi chưa có danh mục. Thiếu model hay vector thì vẫn
    dựng được, chỉ mất ứng viên ngữ nghĩa và semantic_status nêu lý do."""
    with psycopg.connect(config.database_url, connect_timeout=5) as conn:
        catalog = load_catalog(conn)
    clips = catalog.clips
    media = MediaLibrary(config.media_dir, clips)
    illustrations = IllustrationLibrary(config.illustration_dir, clips)
    semantic: PgVectorIndex | None = None
    detail = "chưa cấu hình thư mục model embedding"
    if config.model_dir is not None:
        try:
            encoder = Encoder(E5_SMALL, config.model_dir)
            semantic, detail = (
                PgVectorIndex(config.database_url, catalog, encoder),
                E5_SMALL.key,
            )
        except (ModelUnavailable, SemanticUnavailable) as error:
            detail = str(error)
    if semantic is None:
        logger.warning("semantic_disabled: %s", detail)
    service = HybridLookup(
        catalog,
        semantic=semantic,
        semantic_detail=detail,
        media=_Resolver(media, illustrations),
    )
    return LookupBackend(service, media, illustrations, lambda: service.semantic_status, catalog)


class LazyBackend:
    """Nạp ở lần dùng đầu và thử lại khi PostgreSQL hoặc danh mục chưa sẵn sàng lúc khởi động."""

    def __init__(
        self, config: LookupConfig, build: Callable[[LookupConfig], LookupBackend] = build_backend
    ) -> None:
        self._config = config
        self._build = build
        self._backend: LookupBackend | None = None
        self._problem = "chưa nạp danh mục"
        self._failed_at = float("-inf")
        self._lock = threading.Lock()

    def __call__(self) -> LookupBackend:
        with self._lock:
            if self._backend is None and time.monotonic() - self._failed_at >= _RETRY_AFTER_S:
                try:
                    self._backend = self._build(self._config)
                except CatalogError as error:
                    self._problem, self._failed_at = str(error), time.monotonic()
                except psycopg.Error as error:
                    # Câu lỗi của driver có thể chứa chuỗi kết nối.
                    self._problem = f"không đọc được danh mục ({type(error).__name__})"
                    self._failed_at = time.monotonic()
            if self._backend is None:
                raise ApiFailure(ErrorCode.NOT_READY, "Tra cứu chưa sẵn sàng", [self._problem])
            return self._backend

    def problem(self) -> str | None:
        """Kiểm cho /readyz. Mất riêng phần ngữ nghĩa không tính là hỏng."""
        try:
            self()
        except ApiFailure:
            return self._problem
        return None


def create_lookup_router(backend: Callable[[], LookupBackend]) -> APIRouter:
    router = APIRouter()

    @router.post("/v1/lookup")
    def lookup(request: LookupRequest) -> LookupResponse:
        return backend().service.lookup(request)

    @router.get("/v1/lookup/status")
    def status() -> dict[str, object]:
        """Client/đánh giá dùng để thấy phần ngữ nghĩa hay minh hoạ đang tắt và vì sao."""
        current = backend()
        semantic = current.semantic_status()
        snapshot, problem = current.illustrations.status
        return {
            "catalog_version": current.catalog.version,
            "labels": len(current.catalog.labels),
            "entries": len(current.catalog.clips),
            "playable_entries": len(current.media),
            "semantic": {"available": semantic.available, "detail": semantic.detail},
            "illustrations": {"snapshot_version": snapshot, "problem": problem},
        }

    @router.api_route("/v1/media/{entry_id}", methods=["GET", "HEAD"])
    def media(entry_id: str) -> Response:
        found = backend().media.open(entry_id)
        if found is None:
            raise ApiFailure(ErrorCode.NOT_FOUND, "Không có clip này")
        path, info, content_type = found
        return FileResponse(
            path,
            media_type=content_type,
            stat_result=info,
            headers={"x-content-type-options": "nosniff"},
        )

    @router.get("/v1/illustrations/{entry_id}/{set_version}/{step_index}")
    def illustration(
        entry_id: str, set_version: str, step_index: Annotated[int, PathParam(ge=1, le=100)]
    ) -> Response:
        found = backend().illustrations.image(entry_id, set_version, step_index)
        if found is None:
            raise ApiFailure(ErrorCode.NOT_FOUND, "Không có ảnh minh hoạ này")
        data, content_type = found
        # no-store: ảnh bị thu hồi phải biến mất ngay, không sống tiếp trong bộ nhớ đệm.
        return Response(
            data,
            media_type=content_type,
            headers={"x-content-type-options": "nosniff", "cache-control": "no-store"},
        )

    return router
