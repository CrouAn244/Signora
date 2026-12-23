import os
import uuid
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest

from services.api.database import database_problem
from services.api.migrate import MIGRATIONS_DIR, MigrationError, load_migrations, main, migrate

TABLE = "SELECT to_regclass('demo') IS NOT NULL"


def write(directory: Path, number: int, name: str, up: str, down: str) -> None:
    (directory / f"{number:04d}_{name}.up.sql").write_text(up, encoding="utf-8")
    (directory / f"{number:04d}_{name}.down.sql").write_text(down, encoding="utf-8")


def with_base(directory: Path) -> Path:
    for path in MIGRATIONS_DIR.glob("0001_*.sql"):
        (directory / path.name).write_bytes(path.read_bytes())
    return directory


# --- đọc tệp, không cần DB ---


def test_repo_migrations_are_well_formed() -> None:
    assert load_migrations()[0].name == "init"


@pytest.mark.parametrize("kind", ["gap", "no_down", "bad_name", "duplicate"])
def test_malformed_directory_rejected(tmp_path: Path, kind: str) -> None:
    with_base(tmp_path)
    if kind == "gap":
        write(tmp_path, 3, "demo", "SELECT 1", "SELECT 1")
    elif kind == "no_down":
        (tmp_path / "0002_demo.up.sql").write_text("SELECT 1", encoding="utf-8")
    elif kind == "bad_name":
        (tmp_path / "2_demo.sql").write_text("SELECT 1", encoding="utf-8")
    else:
        write(tmp_path, 1, "khac", "SELECT 1", "SELECT 1")
    with pytest.raises(MigrationError):
        load_migrations(tmp_path)


def test_checksum_ignores_line_endings(tmp_path: Path) -> None:
    for name, newline in (("a", b"\n"), ("b", b"\r\n")):
        (tmp_path / name).mkdir()
        for side in ("up", "down"):
            path = tmp_path / name / f"0001_x.{side}.sql"
            path.write_bytes(b"SELECT 1;" + newline + b"SELECT 2;")
    first, second = (load_migrations(tmp_path / n)[0].checksum for n in "ab")
    assert first == second


def test_unreachable_database_is_reported_without_secret() -> None:
    problem = database_problem("postgresql://u:matkhau@127.0.0.1:1/x")
    assert problem is not None and "matkhau" not in problem


# --- PostgreSQL + pgvector thật ---


@pytest.fixture
def database() -> Iterator[str]:
    """Một DB trống riêng cho từng test, xoá khi xong."""
    server = os.environ.get("SIGNORA_TEST_DATABASE_URL")
    if not server:
        pytest.skip("chưa đặt SIGNORA_TEST_DATABASE_URL")
    name = f"test_{uuid.uuid4().hex}"
    with psycopg.connect(server, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"'.encode())
        yield urlunsplit(urlsplit(server)._replace(path=f"/{name}"))
        conn.execute(f'DROP DATABASE "{name}" WITH (FORCE)'.encode())


def exists(url: str) -> bool:
    with psycopg.connect(url) as conn:
        row = conn.execute(TABLE).fetchone()
    assert row is not None
    return bool(row[0])


@pytest.mark.postgres
def test_repo_migrations_up_down_up(database: str) -> None:
    count = len(load_migrations())
    assert database_problem(database) is not None
    assert len(migrate(database)) == count
    assert database_problem(database) is None
    assert migrate(database) == []
    assert len(migrate(database, 0)) == count
    with psycopg.connect(database) as conn:
        left = conn.execute(
            "SELECT count(*) FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace"
            " WHERE n.nspname = 'public'"
        ).fetchone()
        assert left == (0,), "bước lùi phải gỡ hết"
        assert (
            conn.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'").fetchone() is None
        )
    assert len(migrate(database)) == count
    with psycopg.connect(database) as conn:
        assert conn.execute("SELECT '[1,2]'::vector <-> '[1,3]'::vector").fetchone() == (1.0,)


@pytest.mark.postgres
def test_failed_migration_rolls_back_whole_file(database: str, tmp_path: Path) -> None:
    with_base(tmp_path)
    write(tmp_path, 2, "demo", "CREATE TABLE demo (id int); SELECT 1/0;", "DROP TABLE demo;")
    with pytest.raises(psycopg.errors.DivisionByZero):
        migrate(database, directory=tmp_path)
    assert not exists(database)
    write(tmp_path, 2, "demo", "CREATE TABLE demo (id int); SELECT 1;", "DROP TABLE demo;")
    assert migrate(database, directory=tmp_path) == ["up 0002_demo"]
    assert migrate(database, 1, tmp_path) == ["down 0002_demo"] and not exists(database)


@pytest.mark.postgres
def test_edited_or_newer_migration_refused(database: str, tmp_path: Path) -> None:
    with_base(tmp_path)
    write(tmp_path, 2, "demo", "CREATE TABLE demo (id int);", "DROP TABLE demo;")
    migrate(database, directory=tmp_path)
    assert database_problem(database, tmp_path) is None
    write(tmp_path, 2, "demo", "CREATE TABLE demo (id bigint);", "DROP TABLE demo;")
    assert database_problem(database, tmp_path) is not None
    with pytest.raises(MigrationError, match="bị sửa"):
        migrate(database, directory=tmp_path)
    for side in ("up", "down"):
        (tmp_path / f"0002_demo.{side}.sql").unlink()
    with pytest.raises(MigrationError, match="mới hơn"):
        migrate(database, directory=tmp_path)


@pytest.mark.postgres
def test_cli_down_goes_back_one_step(
    database: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SIGNORA_DATABASE_URL", database)
    count = len(load_migrations())
    assert main(["up"]) == 0
    assert main(["down"]) == 0
    assert main(["up", "--to", "0"]) == (1 if count > 1 else 0)
    capsys.readouterr()
    assert main(["head"]) == main(["current"]) == 0
    assert capsys.readouterr().out.split() == [str(count), str(count - 1)]
    assert main(["status"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.endswith("chưa chạy") for line in lines] == [False] * (count - 1) + [True]
