"""JSON Schema của hợp đồng API, lưu ở docs/api/ để client ngoài Python đối chiếu.

python scripts/contract_schemas.py    ghi lại mọi tệp sau khi đổi signora.contracts

Schema chỉ nêu kiểu, khoảng giá trị và trường bắt buộc. Quy tắc giữa các trường (thứ tự frame, nội
dung base64, nhãn theo status...) nằm trong validator của signora.contracts và API vẫn kiểm.
"""

import json
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from signora.contracts.bundle import BundleManifest
from signora.contracts.lookup import LookupRequest, LookupResponse
from signora.contracts.results import ApiError, SegmentResult, VersionInfo
from signora.contracts.sequence import KeypointSequence
from signora.contracts.stream import CLIENT_MESSAGE, SERVER_MESSAGE

FOLDER = Path(__file__).resolve().parents[1] / "docs/api"
CONTRACTS: dict[str, dict[str, Any]] = {
    "rest": {m.__name__: m for m in (KeypointSequence, SegmentResult, VersionInfo, ApiError)},
    "stream": {"ClientMessage": CLIENT_MESSAGE, "ServerMessage": SERVER_MESSAGE},
    "lookup": {m.__name__: m for m in (LookupRequest, LookupResponse)},
    "bundle": {BundleManifest.__name__: BundleManifest},
}


def build(name: str) -> dict[str, Any]:
    """Mỗi tệp gom định nghĩa trong $defs; thông điệp gốc nêu ở anyOf."""
    roots = {
        key: value if isinstance(value, TypeAdapter) else TypeAdapter(value)
        for key, value in CONTRACTS[name].items()
    }
    schemas, shared = TypeAdapter.json_schemas(
        [(key, "validation", adapter) for key, adapter in roots.items()]
    )
    definitions = shared.get("$defs", {})
    for (key, _), schema in schemas.items():
        definitions.setdefault(key, schema)  # model đã có sẵn trong $defs, union thì chưa
    for schema in definitions.values():
        # Server phân loại theo type nên thiếu là bị từ chối, dù model Python có giá trị sẵn.
        if "const" in schema.get("properties", {}).get("type", {}):
            schema["required"] = ["type", *schema.get("required", [])]
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"Signora {name}",
        "anyOf": [{"$ref": f"#/$defs/{key}"} for key in roots],
        "$defs": dict(sorted(definitions.items())),
    }


def render(name: str) -> str:
    return json.dumps(build(name), ensure_ascii=False, indent=2) + "\n"


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name in CONTRACTS:
        path = FOLDER / f"{name}.schema.json"
        path.write_text(render(name), encoding="utf-8", newline="\n")
        print(path)


if __name__ == "__main__":
    main()
