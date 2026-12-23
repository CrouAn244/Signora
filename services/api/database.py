"""Kiểm PostgreSQL thật cho /readyz: kết nối được, có pgvector, migration không thiếu/lệch."""

from pathlib import Path

import psycopg

from services.api.migrate import MIGRATIONS_DIR, applied, load_migrations


def database_problem(url: str, directory: Path = MIGRATIONS_DIR) -> str | None:
    """None nghĩa là sẵn sàng. Không trả câu lỗi của driver vì có thể chứa chuỗi kết nối."""
    try:
        with psycopg.connect(url, connect_timeout=3, options="-c statement_timeout=3000") as conn:
            if not conn.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'").fetchone():
                return "thiếu extension vector"
            done = applied(conn)
    except psycopg.Error as error:
        return f"không dùng được PostgreSQL ({type(error).__name__})"
    expected = {m.version: m.checksum for m in load_migrations(directory)}
    if done != expected:
        return "migration thiếu hoặc lệch, chạy: python -m services.api.migrate up"
    return None
