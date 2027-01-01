"""Schema migrations: numbered SQL files applied in order, never at API start-up.

    python -m resolvelane.store migrate      # apply what is pending (the compose `migrate` service)
    python -m resolvelane.store status       # print the applied and the supported version

Each file runs in its own transaction and is recorded in ``schema_migrations``. The runner holds
an advisory lock so two migrators never interleave, and sets ``lock_timeout``: a migration stuck
behind a long transaction fails after the timeout (30 s by default) instead of queuing, and every
queued query behind it with it (Appendix C7.4). It connects outside the pool, so closing the
connection releases whatever it held.

A process checks the schema before serving: it runs on the version it was built for, or one
expand step newer (so a rolled-back image still runs), and refuses anything else.
"""

from __future__ import annotations

import logging
import re
import zlib
from dataclasses import dataclass
from pathlib import Path

import psycopg

from resolvelane.store.db import Database

logger = logging.getLogger("resolvelane.store.migrate")

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
_FILE = re.compile(r"^(\d{4})_([a-z0-9_]+)\.sql$")
DEFAULT_LOCK_TIMEOUT_S = 30.0


class SchemaMismatch(RuntimeError):
    """The database's schema is not one this code can run on."""


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    path: Path

    @property
    def sql(self) -> str:
        return self.path.read_text(encoding="utf-8")


def migrations(directory: Path = MIGRATIONS_DIR) -> list[Migration]:
    found = []
    for path in sorted(directory.glob("*.sql")):
        match = _FILE.match(path.name)
        if match is None:
            raise ValueError(f"migration file {path.name} is not named NNNN_name.sql")
        found.append(Migration(int(match.group(1)), match.group(2), path))
    versions = [migration.version for migration in found]
    if versions != list(range(1, len(found) + 1)):
        raise ValueError(f"migrations must be numbered 1, 2, 3, ... without gaps; found {versions}")
    return found


def supported_version(directory: Path = MIGRATIONS_DIR) -> int:
    return len(migrations(directory))


def _advisory_key(database: Database) -> int:
    # One key per schema, so scratch schemas migrate independently of each other.
    return zlib.crc32(f"resolvelane.migrate:{database.schema or 'public'}".encode())


def applied_version(connection: psycopg.Connection) -> int | None:
    """The newest applied migration, or None if the database was never migrated."""
    exists = connection.execute("SELECT to_regclass('schema_migrations') IS NOT NULL AS found").fetchone()
    if not _value(exists):
        return None
    row = connection.execute("SELECT max(version) AS version FROM schema_migrations").fetchone()
    return _value(row) or 0


def _value(row):
    if row is None:
        return None
    return next(iter(row.values())) if isinstance(row, dict) else row[0]


def migrate(database: Database, lock_timeout_s: float = DEFAULT_LOCK_TIMEOUT_S,
            directory: Path = MIGRATIONS_DIR, quiet: bool = False) -> list[int]:
    """Apply every pending migration; returns the versions applied."""
    pending_files = migrations(directory)
    applied: list[int] = []
    with database.connect() as connection:
        # Session level, so it covers the advisory lock and every statement of every file.
        connection.execute(f"SET lock_timeout = '{int(lock_timeout_s * 1000)}ms'")
        key = _advisory_key(database)
        connection.execute("SELECT pg_advisory_lock(%s)", (key,))
        try:
            connection.execute("""CREATE TABLE IF NOT EXISTS schema_migrations (
                                      version integer PRIMARY KEY,
                                      name text NOT NULL,
                                      applied_at timestamptz NOT NULL DEFAULT now())""")
            current = applied_version(connection) or 0
            # One ahead is a rolled-back release: this code runs on it (check_schema), so apply nothing.
            if current > len(pending_files) + 1:
                raise SchemaMismatch(f"The database has schema version {current}; this code knows migrations up "
                                     f"to {len(pending_files)} and runs on {len(pending_files) + 1}")
            if current == len(pending_files) + 1 and not quiet:
                logger.warning("migrate_skipped schema_version=%d supported=%d (a newer release applied it)",
                               current, len(pending_files))
            for migration in pending_files[current:]:
                with connection.transaction():
                    connection.execute(migration.sql)
                    connection.execute("INSERT INTO schema_migrations (version, name) VALUES (%s, %s)",
                                       (migration.version, migration.name))
                applied.append(migration.version)
                if not quiet:
                    logger.info("migration_applied version=%d name=%s", migration.version, migration.name)
        finally:
            if not connection.broken:
                connection.execute("SELECT pg_advisory_unlock(%s)", (key,))
    return applied


def check_schema(database: Database, directory: Path = MIGRATIONS_DIR) -> int:
    """The database's schema version, if this code can run on it; raises SchemaMismatch otherwise."""
    expected = supported_version(directory)
    with database.connection() as connection:
        version = applied_version(connection)
    where = f"The database{f' schema {database.schema}' if database.schema else ''}"
    if version is None:
        raise SchemaMismatch(f"{where} has no schema; run `python -m resolvelane.store migrate`")
    if version < expected:
        raise SchemaMismatch(f"{where} has schema version {version}; this version of ResolveLane needs "
                             f"{expected}; run `python -m resolvelane.store migrate`")
    if version > expected + 1:
        raise SchemaMismatch(f"{where} has schema version {version}; this version of ResolveLane supports "
                             f"{expected} and {expected + 1}")
    return version
