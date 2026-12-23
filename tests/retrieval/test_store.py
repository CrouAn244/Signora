"""PostgreSQL + pgvector thật; vector tổng hợp nên không cần model."""

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import psycopg
import pytest
from numpy.typing import NDArray

from scripts import seed_catalog as seed_script
from services.api.lookup_routes import LazyBackend, LookupConfig
from services.api.migrate import load_migrations, migrate
from signora.contracts.lookup import LookupRequest
from signora.retrieval.catalog import CatalogError
from signora.retrieval.embedding import E5_SMALL, Encoder
from signora.retrieval.service import HybridLookup, SemanticUnavailable
from signora.retrieval.store import PgVectorIndex, load_catalog, seed_catalog
from tests.retrieval.helpers import make_catalog

pytestmark = pytest.mark.postgres
SHA = "a" * 64


class HashEncoder:
    """Vector đơn vị xác định theo văn bản; cùng văn bản thì cosine bằng 1."""

    model = E5_SMALL

    def __init__(self) -> None:
        self.passage_calls = 0

    def queries(self, texts: Sequence[str]) -> NDArray[np.float32]:
        rows = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")
            row = np.random.default_rng(seed).normal(size=384).astype(np.float32)
            rows.append(row / np.linalg.norm(row))
        return np.stack(rows)

    def passages(self, texts: Sequence[str]) -> NDArray[np.float32]:
        self.passage_calls += 1
        return self.queries(texts)


def encoder() -> tuple[Encoder, HashEncoder]:
    fake = HashEncoder()
    return cast(Encoder, fake), fake


def counts(conn: psycopg.Connection[Any]) -> list[int]:
    tables = ("catalogs", "labels", "entries", "embeddings")
    rows = [conn.execute(f"SELECT count(*) FROM lookup_{t}".encode()).fetchone() for t in tables]
    return [row[0] for row in rows if row]


def test_retrieval_migrations_down_and_up_again(database: str) -> None:
    count = len(load_migrations())
    assert len(migrate(database, 1)) == count - 1
    with psycopg.connect(database) as conn:
        left = conn.execute(
            "SELECT relname FROM pg_class"
            " WHERE relkind = 'r' AND relnamespace = 'public'::regnamespace"
        ).fetchall()
    assert left == [("schema_migrations",)]
    assert len(migrate(database)) == count - 1


def test_seed_is_idempotent_and_round_trips(database: str) -> None:
    catalog = make_catalog()
    real, fake = encoder()
    with psycopg.connect(database) as conn:
        added = seed_catalog(conn, catalog, SHA, real)
        size = len(catalog.labels)
        assert added == {"labels": size, "entries": size, "embeddings": size}
        before = counts(conn)
        assert set(seed_catalog(conn, catalog, SHA, real).values()) == {0}
        assert set(seed_catalog(conn, catalog, SHA, None).values()) == {0}
        assert counts(conn) == before and fake.passage_calls == 1
        assert load_catalog(conn) == catalog
        row = conn.execute("SELECT DISTINCT region, rights_status FROM lookup_entries").fetchall()
        assert row == [(None, "chưa xác minh từng clip, chỉ demo học tập local")]


def test_new_catalog_replaces_current_and_can_roll_back(database: str) -> None:
    old, new = make_catalog(), make_catalog(["một_nhãn", "nhãn_khác"])
    with psycopg.connect(database) as conn:
        seed_catalog(conn, old, SHA)
        seed_catalog(conn, new, SHA)
        assert load_catalog(conn).version == new.version
        assert set(seed_catalog(conn, old, SHA).values()) == {0}
        assert load_catalog(conn) == old


def test_failed_seed_leaves_previous_catalog(database: str) -> None:
    class Broken(HashEncoder):
        def passages(self, texts: Sequence[str]) -> NDArray[np.float32]:
            raise RuntimeError("hết bộ nhớ")

    old = make_catalog()
    with psycopg.connect(database) as conn:
        seed_catalog(conn, old, SHA)
        with pytest.raises(RuntimeError):
            seed_catalog(conn, make_catalog(["x"]), SHA, cast(Encoder, Broken()))
        assert load_catalog(conn) == old and counts(conn)[0] == 1


def test_tampered_or_missing_catalog_is_refused(database: str) -> None:
    with psycopg.connect(database) as conn:
        with pytest.raises(CatalogError, match="chưa seed"):
            load_catalog(conn)
        seed_catalog(conn, make_catalog(), SHA)
        conn.execute("UPDATE lookup_entries SET size_bytes = size_bytes + 1 WHERE label_id = 0")
        with pytest.raises(CatalogError, match="không khớp"):
            load_catalog(conn)


def test_pgvector_returns_cosine_and_survives_lost_connection(database: str) -> None:
    catalog = make_catalog()
    real, _ = encoder()
    with psycopg.connect(database) as conn:
        seed_catalog(conn, catalog, SHA)
        with pytest.raises(SemanticUnavailable, match="chưa seed vector"):
            PgVectorIndex(database, catalog, real)
        seed_catalog(conn, catalog, SHA, real)
    index = PgVectorIndex(database, catalog, real)
    [first, second] = index.search(["tự tin", "phở"], 3)
    assert catalog.labels[first[0][0]].label_vi == "tự tin"
    assert catalog.labels[second[0][0]].label_vi == "phở"
    assert first[0][1] == pytest.approx(1, abs=1e-5) and first[1][1] < 0.5
    vectors = real.queries([label.label_vi for label in catalog.labels])
    expected = sorted(vectors @ real.queries(["tự tin"])[0], reverse=True)[:3]
    assert [score for _, score in first] == pytest.approx(expected, abs=1e-5)

    service = HybridLookup(catalog, semantic=index, semantic_detail="m", semantic_min_score=-1)
    with psycopg.connect(database, autocommit=True) as conn:
        conn.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity"
            " WHERE datname = current_database() AND pid <> pg_backend_pid()"
        )
    request = LookupRequest(text="xyz")
    assert not service.lookup(request).matches and not service.semantic_status.available
    assert service.lookup(request).matches and service.semantic_status.available
    index.close()


def test_seed_script_then_backend_without_model(
    database: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("SIGNORA_DATABASE_URL", database)
    assert seed_script.main([]) == 0
    assert "1182 nhãn, 7664 entry" in capsys.readouterr().out
    assert seed_script.main([]) == 0
    assert "labels 0, entries 0, embeddings 0" in capsys.readouterr().out
    backend = LazyBackend(LookupConfig(database, model_dir=tmp_path))
    assert backend.problem() is None
    status = backend().semantic_status()
    assert not status.available and status.detail == "thiếu tệp model config.json"
    [match] = backend().service.lookup(LookupRequest(text="Tự tin")).matches
    assert match.match_type == "exact" and match.variants[0].video_url is None
