import os
import uuid
from collections.abc import Iterator
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest

from services.api.migrate import migrate


@pytest.fixture
def database() -> Iterator[str]:
    """DB riêng đã chạy đủ migration, xoá khi xong."""
    server = os.environ.get("SIGNORA_TEST_DATABASE_URL")
    if not server:
        pytest.skip("chưa đặt SIGNORA_TEST_DATABASE_URL")
    name = f"test_{uuid.uuid4().hex}"
    with psycopg.connect(server, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"'.encode())
        try:
            url = urlunsplit(urlsplit(server)._replace(path=f"/{name}"))
            migrate(url)
            yield url
        finally:
            conn.execute(f'DROP DATABASE "{name}" WITH (FORCE)'.encode())
