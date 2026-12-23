"""Nạp danh mục tra cứu vào PostgreSQL: python scripts/seed_catalog.py [--model-dir DIR].

Cần SIGNORA_DATABASE_URL trỏ tới tài khoản được ghi và migration đã chạy. Chạy lại nhiều lần cho
cùng inventory không thêm dòng nào. Không có --model-dir thì chỉ nạp danh mục, chưa có vector.
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import psycopg

from signora.retrieval.catalog import CatalogError, read_inventory
from signora.retrieval.embedding import E5_SMALL, Encoder, ModelUnavailable
from signora.retrieval.store import seed_catalog

INVENTORY = Path(__file__).resolve().parents[1] / "manifests" / "viesign" / "inventory.csv"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    parser.add_argument("--model-dir", type=Path, help="thư mục models đã tải e5-small")
    args = parser.parse_args(argv)
    url = os.environ.get("SIGNORA_DATABASE_URL", "")
    if not url:
        print("Thiếu SIGNORA_DATABASE_URL", file=sys.stderr)
        return 2
    try:
        # Bỏ CR để checkout CRLF và LF cho cùng hash.
        data = args.inventory.read_bytes().replace(b"\r\n", b"\n")
        catalog = read_inventory(data)
        encoder = Encoder(E5_SMALL, args.model_dir) if args.model_dir else None
        with psycopg.connect(url, connect_timeout=5) as conn:
            added = seed_catalog(conn, catalog, hashlib.sha256(data).hexdigest(), encoder)
    except (OSError, CatalogError, ModelUnavailable, psycopg.Error) as error:
        print(f"Không nạp được danh mục: {error}", file=sys.stderr)
        return 1
    print(f"{catalog.version}: {len(catalog.labels)} nhãn, {len(catalog.clips)} entry")
    print("thêm mới: " + ", ".join(f"{name} {count}" for name, count in added.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
