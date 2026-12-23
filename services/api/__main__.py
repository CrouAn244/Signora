"""python -m services.api: chạy API thật theo biến môi trường SIGNORA_*."""

import importlib
from typing import Any

import uvicorn
from fastapi import APIRouter, FastAPI

from services.api.app import ReadinessCheck, create_app
from services.api.database import database_problem
from services.api.engine import SegmenterFactory
from services.api.logs import configure_logging, log
from services.api.settings import Settings
from signora.contracts.interfaces import Recognizer
from signora.contracts.sequence import MAX_WS_MESSAGE_BYTES


def build_app(settings: Settings) -> FastAPI:
    recognizer: Recognizer | None = None
    segmenter: SegmenterFactory | None = None
    problem: str | None = None
    if settings.bundle_dir is None:
        problem = "chưa đặt SIGNORA_BUNDLE_DIR"
    else:
        try:
            bundle: Any = importlib.import_module("signora.bundle")
            recognizer = bundle.load_bundle(
                settings.bundle_dir,
                expected_role=settings.expected_role,
                expected_digest=settings.expected_digest,
            )
            segmenter = importlib.import_module("signora.segmentation").PauseSegmenter
        except Exception as error:
            # API vẫn lên để /readyz báo hỏng. Lúc này chưa có dữ liệu phiên nên log được câu lỗi.
            log("bundle_load_failed", level=40, exc_info=True, reason=str(error))
            problem = f"không nạp được bundle ({type(error).__name__})"
    checks: dict[str, ReadinessCheck] = {}
    routers: list[APIRouter] = []
    if settings.database_url is not None:
        url = settings.database_url.get_secret_value()
        checks["database"] = lambda: database_problem(url)
        lookup: Any = importlib.import_module("services.api.lookup_routes")
        backend = lookup.LazyBackend(
            lookup.LookupConfig(
                url, settings.media_dir, settings.model_dir, settings.illustration_dir
            )
        )
        checks["lookup"] = backend.problem
        routers.append(lookup.create_lookup_router(backend))
    return create_app(
        settings,
        recognizer,
        segmenter_factory=segmenter,
        routers=routers,
        checks=checks,
        bundle_error=problem,
    )


def main() -> None:
    settings = Settings.from_env()
    configure_logging(settings.log_level)
    uvicorn.run(
        build_app(settings),
        host=settings.host,
        port=settings.port,
        log_config=None,
        access_log=False,
        # Rộng hơn trần hợp đồng một chút để API tự trả lỗi rõ thay vì thư viện cắt kết nối.
        ws_max_size=2 * MAX_WS_MESSAGE_BYTES,
        ws_per_message_deflate=False,
        server_header=False,
        timeout_graceful_shutdown=5,
    )


if __name__ == "__main__":
    main()
