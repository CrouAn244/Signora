"""Lỗi REST theo ApiError. Mô tả lỗi chỉ gửi lại cho client, không ghi vào log."""

from fastapi.responses import JSONResponse
from pydantic import ValidationError
from pydantic_core import ErrorDetails

from signora.contracts.results import ApiError, ErrorCode

HTTP_STATUS = {
    ErrorCode.INVALID_PAYLOAD: 422,
    ErrorCode.PAYLOAD_TOO_LARGE: 413,
    ErrorCode.INCOMPATIBLE: 409,
    ErrorCode.NOT_READY: 503,
    ErrorCode.NOT_FOUND: 404,
    ErrorCode.BUFFER_OVERFLOW: 503,
    ErrorCode.SESSION_LIMIT: 429,
    ErrorCode.PROTOCOL: 400,
    ErrorCode.TIMEOUT: 504,
    ErrorCode.INTERNAL: 500,
}
MAX_DETAILS = 5


class ApiFailure(Exception):
    """Ném từ route; status mặc định suy từ code."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        details: list[str] | None = None,
        *,
        status: int | None = None,
    ) -> None:
        super().__init__(code.value)
        self.error = ApiError(code=code, message=message, details=details or [])
        self.status = status or HTTP_STATUS[code]


def error_response(error: ApiError, status: int) -> JSONResponse:
    # Đóng kết nối khi từ chối: client có thể vẫn đang gửi dở body.
    headers = {"connection": "close"} if status in (408, 413) else None
    return JSONResponse(error.model_dump(mode="json"), status_code=status, headers=headers)


def describe(errors: list[ErrorDetails]) -> list[str]:
    """Vị trí + loại lỗi. Bỏ `input` và chỉ giữ msg của kiểm tra trong hợp đồng."""
    lines = []
    for item in errors[:MAX_DETAILS]:
        # Khoá lạ là chuỗi do client đặt nên không đưa vào loc.
        loc = item["loc"][:-1] if item["type"] == "extra_forbidden" else item["loc"]
        where = ".".join(str(part) for part in loc) or "body"
        lines.append(f"{where}: {item['msg']}"[:200])
    if len(errors) > MAX_DETAILS:
        lines.append(f"và {len(errors) - MAX_DETAILS} lỗi khác")
    return lines


def validation_failure(error: ValidationError) -> ApiFailure:
    errors = error.errors(include_url=False, include_context=False, include_input=False)
    if any(item["type"] == "too_long" and item["loc"][-1:] == ("frames",) for item in errors):
        return ApiFailure(
            ErrorCode.PAYLOAD_TOO_LARGE, "Quá số frame cho phép trong một lần gửi", describe(errors)
        )
    return ApiFailure(ErrorCode.INVALID_PAYLOAD, "Dữ liệu không đúng hợp đồng", describe(errors))
