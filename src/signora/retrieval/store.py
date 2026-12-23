"""Danh mục và vector trong PostgreSQL + pgvector."""

import threading
from collections.abc import Sequence
from typing import Any

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector

from signora.retrieval.catalog import (
    ATTRIBUTION,
    RIGHTS_STATUS,
    Catalog,
    CatalogError,
    Clip,
    build_catalog,
)
from signora.retrieval.embedding import Encoder
from signora.retrieval.service import SemanticUnavailable

Connection = psycopg.Connection[tuple[Any, ...]]
_SEED_LOCK = 7_401_302


def seed_catalog(
    conn: Connection, catalog: Catalog, inventory_sha256: str, encoder: Encoder | None = None
) -> dict[str, int]:
    """Ghi danh mục rồi đặt làm hiện hành, trong một transaction. Chạy lại không đổi gì.

    Trả số dòng thực sự thêm vào từng bảng. encoder None: giữ nguyên vector đã có.
    """
    added = {"labels": 0, "entries": 0, "embeddings": 0}
    version = catalog.version
    if encoder is not None:
        register_vector(conn)  # cursor chép bộ chuyển kiểu lúc tạo nên phải đăng ký trước
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_xact_lock(%s)", (_SEED_LOCK,))
        cur.execute(
            "INSERT INTO lookup_catalogs (catalog_version, inventory_sha256) VALUES (%s, %s)"
            " ON CONFLICT DO NOTHING",
            (version, inventory_sha256),
        )
        if cur.rowcount:
            cur.executemany(
                "INSERT INTO lookup_labels (catalog_version, label_id, source_label)"
                " VALUES (%s, %s, %s)",
                [(version, label.label_id, label.source) for label in catalog.labels],
            )
            added["labels"] = cur.rowcount
            cur.executemany(
                "INSERT INTO lookup_entries (catalog_version, entry_id, label_id, file_name,"
                " size_bytes, sha256, decode_ok, variant_code, attribution, rights_status)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (
                        version,
                        clip.entry_id,
                        label.label_id,
                        clip.file_name,
                        clip.size_bytes,
                        clip.sha256,
                        clip.decode_ok,
                        clip.variant_code,
                        ATTRIBUTION,
                        RIGHTS_STATUS,
                    )
                    for label in catalog.labels
                    for clip in label.clips
                ],
            )
            added["entries"] = cur.rowcount
        if encoder is not None and not _embedded(cur, catalog, encoder.model.key):
            vectors = encoder.passages([label.label_vi for label in catalog.labels])
            cur.executemany(
                "INSERT INTO lookup_embeddings (catalog_version, label_id, model_key, embedding)"
                " VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
                [
                    (version, label.label_id, encoder.model.key, Vector(vector))
                    for label, vector in zip(catalog.labels, vectors, strict=True)
                ],
            )
            added["embeddings"] = cur.rowcount
        cur.execute(
            "UPDATE lookup_catalogs SET is_current = false"
            " WHERE is_current AND catalog_version <> %s",
            (version,),
        )
        cur.execute(
            "UPDATE lookup_catalogs SET is_current = true"
            " WHERE catalog_version = %s AND NOT is_current",
            (version,),
        )
    return added


def _embedded(cur: psycopg.Cursor[Any], catalog: Catalog, model_key: str) -> bool:
    cur.execute(
        "SELECT count(*) FROM lookup_embeddings WHERE catalog_version = %s AND model_key = %s",
        (catalog.version, model_key),
    )
    row = cur.fetchone()
    return row is not None and row[0] == len(catalog.labels)


def load_catalog(conn: Connection) -> Catalog:
    """Danh mục hiện hành. Dựng lại version từ nội dung nên dòng bị sửa tay sẽ bị phát hiện."""
    row = conn.execute("SELECT catalog_version FROM lookup_catalogs WHERE is_current").fetchone()
    if row is None:
        raise CatalogError("chưa seed danh mục, chạy scripts/seed_catalog.py")
    rows = conn.execute(
        "SELECT l.source_label, e.entry_id, e.file_name, e.size_bytes, e.sha256, e.decode_ok"
        " FROM lookup_entries e JOIN lookup_labels l USING (catalog_version, label_id)"
        " WHERE catalog_version = %s",
        (row[0],),
    )
    catalog = build_catalog((source, Clip(*values)) for source, *values in rows)
    if catalog.version != row[0]:
        raise CatalogError("nội dung danh mục trong DB không khớp catalog_version")
    return catalog


class PgVectorIndex:
    """Tìm cosine trong pgvector. Một kết nối dùng chung, hỏng thì mở lại ở lượt sau."""

    def __init__(self, url: str, catalog: Catalog, encoder: Encoder) -> None:
        self._url = url
        self._version = catalog.version
        self._encoder = encoder
        self._lock = threading.Lock()
        self._conn: Connection | None = None
        with self._lock:
            conn = self._connect()
            with conn.cursor() as cur:
                complete = _embedded(cur, catalog, encoder.model.key)
        if not complete:
            self.close()
            raise SemanticUnavailable("chưa seed vector cho model và danh mục đang dùng")

    def _connect(self) -> Connection:
        if self._conn is None or self._conn.closed:
            try:
                conn = psycopg.connect(
                    self._url,
                    autocommit=True,
                    connect_timeout=3,
                    options="-c statement_timeout=3000",
                )
                register_vector(conn)
            except psycopg.Error as error:
                raise SemanticUnavailable(f"lỗi PostgreSQL ({type(error).__name__})") from None
            self._conn = conn
        return self._conn

    def search(self, texts: Sequence[str], limit: int) -> list[list[tuple[int, float]]]:
        vectors = self._encoder.queries(texts)
        with self._lock:
            conn = self._connect()
            try:
                return [self._nearest(conn, Vector(vector), limit) for vector in vectors]
            except psycopg.Error as error:
                conn.close()
                raise SemanticUnavailable(f"lỗi PostgreSQL ({type(error).__name__})") from None

    def _nearest(self, conn: Connection, vector: Vector, limit: int) -> list[tuple[int, float]]:
        rows = conn.execute(
            "SELECT label_id, 1 - (embedding <=> %s) AS cosine FROM lookup_embeddings"
            " WHERE catalog_version = %s AND model_key = %s"
            " ORDER BY embedding <=> %s, label_id LIMIT %s",
            (vector, self._version, self._encoder.model.key, vector, limit),
        )
        return [(int(label_id), float(cosine)) for label_id, cosine in rows]

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
