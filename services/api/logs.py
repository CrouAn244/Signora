"""Log JSON một dòng. Chỉ ghi số đo và mã định danh kỹ thuật, không ghi nội dung phiên."""

import json
import logging
import sys
import traceback
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger("signora.api")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info and record.exc_info[0] is not None:
            # Chỉ loại lỗi và vị trí: câu lỗi (nhất là của pydantic, psycopg) có thể chứa dữ liệu.
            entry["error_type"] = record.exc_info[0].__name__
            frames = traceback.extract_tb(record.exc_info[2])[-6:]
            entry["error_at"] = [f"{f.filename}:{f.lineno}:{f.name}" for f in frames]
        return json.dumps(entry, ensure_ascii=False, default=str)


def log(event: str, *, level: int = logging.INFO, exc_info: bool = False, **fields: object) -> None:
    logger.log(level, event, extra={"fields": fields}, exc_info=exc_info)


def configure_logging(level: str) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    for name in ("uvicorn", "uvicorn.error"):
        child = logging.getLogger(name)
        child.handlers.clear()
        child.propagate = True
    # Dòng truy cập do middleware ghi theo mẫu route, không theo URL thật.
    logging.getLogger("uvicorn.access").disabled = True
