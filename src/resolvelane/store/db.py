"""Postgres connections: a pool per process, and scratch schemas for tests and evaluation runs.

Every connection runs in UTC with autocommit off at the pool level: callers open an explicit
transaction (``connection.transaction()``) for everything they do, so nothing is left half
written and nothing holds a transaction across a function boundary it does not own.

A scratch database is a private schema in a real Postgres database, created with the baseline
and dropped on close. It replaces v1's in-memory SQLite: each test or evaluation scenario gets
an empty store of its own, with the same SQL, triggers and locks as production.
"""

from __future__ import annotations

import atexit
import logging
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool, PoolTimeout

from resolvelane.settings import Settings

logger = logging.getLogger("resolvelane.store")

SCRATCH_PREFIX = "scratch_"
# Scratch schemas left behind by a process that died are dropped after this long.
SCRATCH_MAX_AGE_S = 3600

DEFAULT_LOCK_TIMEOUT_S = 5.0
DEFAULT_IDLE_IN_TRANSACTION_TIMEOUT_S = 60.0

_scratch_lock = threading.Lock()
_open_scratch: list["Database"] = []


class StoreBusy(Exception):
    """A lock or a pooled connection was not free in time; the caller may retry shortly."""

    retry_after_s = 1


# Faults of the database or the connection to it, not of the data: a caller should pause and retry
# (the consumer pauses its partition), never treat the input as bad.
TRANSIENT_ERRORS: tuple[type[BaseException], ...] = (StoreBusy, psycopg.OperationalError, psycopg.InterfaceError,
                                                     PoolTimeout)
# A value the columns cannot hold (U+0000 in text, a number out of range): retrying cannot help.
DATA_ERRORS: tuple[type[BaseException], ...] = (psycopg.DataError,)


def _options(schema: str | None, idle_in_transaction_timeout_s: float | None = None) -> str:
    options = "-c TimeZone=UTC"
    if schema is not None:
        options += f" -c search_path={schema}"
    if idle_in_transaction_timeout_s is not None:
        options += f" -c idle_in_transaction_session_timeout={int(idle_in_transaction_timeout_s * 1000)}"
    return options


class Database:
    """A connection pool for one database (and, for scratch stores, one schema in it)."""

    def __init__(self, url: str, *, schema: str | None = None, pool_min: int = 1, pool_max: int = 10,
                 connect_timeout_s: float = 10.0, owns_schema: bool = False,
                 lock_timeout_s: float = DEFAULT_LOCK_TIMEOUT_S,
                 idle_in_transaction_timeout_s: float = DEFAULT_IDLE_IN_TRANSACTION_TIMEOUT_S):
        self.url = url
        self.schema = schema
        self.connect_timeout_s = connect_timeout_s
        self.lock_timeout_s = lock_timeout_s  # applied by CaseStore.write() to its transaction
        self.owns_schema = owns_schema
        # Names this pool's sessions in pg_stat_activity, e.g. to check none idles in a transaction.
        self.application_name = f"resolvelane:{schema or 'public'}"[:63]
        self._closed = False
        self._pool = ConnectionPool(url, min_size=pool_min, max_size=max(pool_min, pool_max), open=True,
                                    timeout=connect_timeout_s, name=f"resolvelane-{schema or 'public'}",
                                    kwargs={"options": _options(schema, idle_in_transaction_timeout_s),
                                            "row_factory": dict_row,
                                            "autocommit": True, "connect_timeout": int(connect_timeout_s),
                                            "application_name": self.application_name})

    @classmethod
    def from_settings(cls, settings: Settings) -> "Database":
        timeouts = {"connect_timeout_s": settings.database_connect_timeout_s,
                    "lock_timeout_s": settings.database_lock_timeout_s,
                    "idle_in_transaction_timeout_s": settings.database_idle_in_transaction_timeout_s}
        if settings.database_scratch:
            return cls.scratch(settings.database_url, **timeouts)
        return cls(settings.database_url, pool_min=settings.database_pool_min,
                   pool_max=settings.database_pool_max, **timeouts)

    @classmethod
    def scratch(cls, url: str, *, connect_timeout_s: float = 10.0, lock_timeout_s: float = DEFAULT_LOCK_TIMEOUT_S,
                idle_in_transaction_timeout_s: float = DEFAULT_IDLE_IN_TRANSACTION_TIMEOUT_S) -> "Database":
        """A new schema with the current schema applied, dropped when the database is closed."""
        from resolvelane.store.migrate import migrate  # migrate imports this module

        schema = f"{SCRATCH_PREFIX}{int(time.time())}_{uuid.uuid4().hex[:12]}"
        with psycopg.connect(url, autocommit=True, connect_timeout=int(connect_timeout_s)) as connection:
            connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        database = cls(url, schema=schema, pool_min=0, pool_max=6, connect_timeout_s=connect_timeout_s,
                       owns_schema=True, lock_timeout_s=lock_timeout_s,
                       idle_in_transaction_timeout_s=idle_in_transaction_timeout_s)
        with _scratch_lock:
            _open_scratch.append(database)
        try:
            migrate(database, quiet=True)
        except BaseException:
            database.close()
            raise
        return database

    @contextmanager
    def connection(self) -> Iterator[psycopg.Connection]:
        """A pooled connection in autocommit mode; open a transaction on it for any work."""
        with ExitStack() as stack:
            try:
                connection = stack.enter_context(self._pool.connection())
            except PoolTimeout as error:
                raise StoreBusy("no database connection was free in time") from error
            yield connection

    def connect(self) -> psycopg.Connection:
        """A connection of its own, outside the pool, for migrations and session-level locks."""
        return psycopg.connect(self.url, autocommit=True, row_factory=dict_row, options=_options(self.schema),
                               connect_timeout=int(self.connect_timeout_s))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._pool.close()
        if self.owns_schema:
            try:
                with psycopg.connect(self.url, autocommit=True,
                                     connect_timeout=int(self.connect_timeout_s)) as connection:
                    connection.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(self.schema)))
            except psycopg.Error as error:  # the server may already be gone at exit
                logger.warning("scratch_schema_not_dropped schema=%s error=%s", self.schema, type(error).__name__)
            with _scratch_lock:
                if self in _open_scratch:
                    _open_scratch.remove(self)

    @property
    def closed(self) -> bool:
        return self._closed


def close_scratch_databases() -> int:
    """Close every scratch database still open in this process; returns how many."""
    with _scratch_lock:
        open_now = list(_open_scratch)
    for database in open_now:
        database.close()
    return len(open_now)


def drop_stale_scratch_schemas(url: str, max_age_s: float = SCRATCH_MAX_AGE_S) -> int:
    """Drop scratch schemas older than ``max_age_s``, left by processes that did not close them."""
    cutoff = time.time() - max_age_s
    dropped = 0
    with psycopg.connect(url, autocommit=True) as connection:
        rows = connection.execute("SELECT nspname FROM pg_namespace WHERE nspname LIKE %s",
                                  (SCRATCH_PREFIX + "%",)).fetchall()
        for (name,) in rows:
            try:
                created = int(name[len(SCRATCH_PREFIX):].split("_", 1)[0])
            except ValueError:
                continue
            if created < cutoff:
                connection.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(name)))
                dropped += 1
    return dropped


atexit.register(close_scratch_databases)
