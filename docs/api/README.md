# Schema của hợp đồng API

Sinh từ `src/signora/contracts/`, không sửa tay. Đổi hợp đồng thì chạy lại `python scripts/contract_schemas.py` rồi commit cùng; test `tests/contracts` đỏ khi tệp lệch mã.

| Tệp | Nội dung |
|---|---|
| `rest.schema.json` | Thân gửi `POST /v1/recognize`, kết quả, `/v1/version`, thân lỗi |
| `stream.schema.json` | Thông điệp hai chiều của WebSocket `/v1/stream` |
| `lookup.schema.json` | `POST /v1/lookup` |
| `bundle.schema.json` | `bundle.json` của gói suy luận |

Schema không diễn đạt được quy tắc giữa các trường: `seq` và `t_ms` tăng nghiêm ngặt, cỡ và dạng base64 của điểm và mask, nhãn theo `status`. Các quy tắc đó nằm trong mã hợp đồng và API vẫn kiểm.

API đang chạy còn có `/openapi.json` cho mọi đường REST. Schema release manifest ở `infra/release.schema.json`.
