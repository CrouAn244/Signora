"""Chạy migration SQL: python -m services.api.migrate up | down [--to N] | status | current | head.

Tệp trong infra/migrations: NNNN_ten.up.sql và NNNN_ten.down.sql, số liên tục từ 0001. Mỗi
migration chạy trong một transaction cùng dòng ghi vào schema_migrations, nên tệp SQL không tự
BEGIN/COMMIT. Tệp up đã chạy mà bị sửa thì checksum lệch và bị từ chối: thêm migration mới.
"""

import argparse
import hashlib
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import psycopg

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "infra" / "migrations"
_NAME = re.compile(r"^(\d{4})_([a-z0-9_]+)\.(up|down)\.sql$")
_LOCK_KEY = 7_401_301  # khoá advisory: hai lượt migrate không chạy chồng


class MigrationError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class Migration:
    version: int
    name: str
    up: str
    down: str

    @property
    def checksum(self) -> str:
        return hashlib.sha256(self.up.encode()).hexdigest()


def load_migrations(directory: Path = MIGRATIONS_DIR) -> list[Migration]:
    found: dict[int, dict[str, tuple[str, str]]] = {}
    for path in sorted(directory.glob("*.sql")):
        match = _NAME.match(path.name)
        if match is None:
            raise MigrationError(f"tên tệp migration sai: {path.name}")
        sides = found.setdefault(int(match[1]), {})
        if match[3] in sides:
            raise MigrationError(f"trùng số migration {match[1]}")
        # Chuẩn hoá CRLF để checksum giống nhau giữa checkout Windows và image Linux.
        sql = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        sides[match[3]] = (match[2], sql)
    if sorted(found) != list(range(1, len(found) + 1)):
        raise MigrationError(f"số migration phải liên tục từ 0001, đang có {sorted(found)}")
    migrations = []
    for version, sides in sorted(found.items()):
        if sides.keys() != {"up", "down"} or sides["up"][0] != sides["down"][0]:
            raise MigrationError(f"migration {version:04d} thiếu cặp up/down cùng tên")
        migrations.append(Migration(version, sides["up"][0], sides["up"][1], sides["down"][1]))
    return migrations


def applied(conn: psycopg.Connection[tuple[object, ...]]) -> dict[int, str]:
    row = conn.execute("SELECT to_regclass('schema_migrations') IS NOT NULL").fetchone()
    if row is None or not row[0]:
        return {}
    rows = conn.execute("SELECT version, checksum FROM schema_migrations ORDER BY version")
    return {int(str(version)): str(checksum) for version, checksum in rows}


def _execute(conn: psycopg.Connection[tuple[object, ...]], sql: str) -> None:
    # Bytes và không tham số: psycopg gửi nguyên văn nên một tệp chứa được nhiều câu lệnh.
    conn.execute(sql.encode())


def migrate(url: str, target: int | None = None, directory: Path = MIGRATIONS_DIR) -> list[str]:
    """Đưa DB về đúng phiên bản target (None: mới nhất, 0: gỡ hết). Trả các bước đã chạy."""
    migrations = load_migrations(directory)
    goal = len(migrations) if target is None else target
    if not 0 <= goal <= len(migrations):
        raise MigrationError(f"không có phiên bản {goal}")
    steps: list[str] = []
    with psycopg.connect(url, connect_timeout=5, autocommit=True) as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (_LOCK_KEY,))
        done = applied(conn)
        for version, checksum in done.items():
            if version > len(migrations):
                raise MigrationError(f"DB có migration {version:04d} mới hơn mã đang chạy")
            if migrations[version - 1].checksum != checksum:
                raise MigrationError(f"migration {version:04d} đã chạy nhưng nội dung bị sửa")
        for migration in migrations:
            if migration.version <= goal and migration.version not in done:
                with conn.transaction():
                    _execute(conn, migration.up)
                    conn.execute(
                        "INSERT INTO schema_migrations (version, name, checksum)"
                        " VALUES (%s, %s, %s)",
                        (migration.version, migration.name, migration.checksum),
                    )
                steps.append(f"up {migration.version:04d}_{migration.name}")
        for migration in reversed(migrations):
            if migration.version > goal and migration.version in done:
                with conn.transaction():
                    # Xoá dòng trước vì bước lùi 0001 xoá luôn bảng schema_migrations.
                    conn.execute(
                        "DELETE FROM schema_migrations WHERE version = %s", (migration.version,)
                    )
                    _execute(conn, migration.down)
                steps.append(f"down {migration.version:04d}_{migration.name}")
    return steps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("up", "down", "status", "current", "head"))
    parser.add_argument("--to", type=int, help="phiên bản đích; mặc định up hết, down một bước")
    args = parser.parse_args(argv)
    if args.action == "head":  # số migration của mã này, không cần DB; deploy.ps1 dùng khi lui
        print(len(load_migrations()))
        return 0
    url = os.environ.get("SIGNORA_DATABASE_URL", "")
    if not url:
        print("Thiếu SIGNORA_DATABASE_URL", file=sys.stderr)
        return 2
    try:
        with psycopg.connect(url, connect_timeout=5) as conn:
            done = applied(conn)
        current = max(done, default=0)
        if args.action == "current":
            print(current)
            return 0
        if args.action == "status":
            for migration in load_migrations():
                state = "đã chạy" if migration.version in done else "chưa chạy"
                print(f"{migration.version:04d}_{migration.name}: {state}")
            return 0
        if args.action == "up":
            goal = len(load_migrations()) if args.to is None else args.to
        else:
            goal = max(current - 1, 0) if args.to is None else args.to
        if (goal < current) if args.action == "up" else (goal > current):
            raise MigrationError(f"{args.action} không đi từ {current} tới {goal}")
        steps = migrate(url, goal)
    except (MigrationError, psycopg.Error) as error:
        print(f"Lỗi migration: {error}", file=sys.stderr)
        return 1
    print("\n".join(steps) or "không có gì để làm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
