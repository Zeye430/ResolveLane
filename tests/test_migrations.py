"""P0 acceptance tests for the schema: test_fresh_install and test_migration_lock_timeout (Appendix D)."""

import json
import os
import shutil
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx
import psycopg
import pytest
from psycopg import sql

from resolvelane.settings import Settings
from resolvelane.store import Database
from resolvelane.store.migrate import (MIGRATIONS_DIR, SchemaMismatch, _advisory_key, applied_version,
                                       check_schema, migrate, migrations, supported_version)

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT = Path(__file__).resolve().parent / "schema" / "baseline.schema.txt"
# Invented tokens for fictional principals.
TOKENS = {"fresh-install-token-customer-101x": {"subject_id": "demo-customer-101", "role": "customer"},
          "fresh-install-token-agent-301-xxxx": {"subject_id": "demo-agent-301", "role": "support_agent"},
          "fresh-install-token-agent-302-xxxx": {"subject_id": "demo-agent-302", "role": "support_agent"},
          "fresh-install-token-operator-501xx": {"subject_id": "demo-operator-501", "role": "operator"}}
CUSTOMER, AGENT, APPROVER, OPERATOR = TOKENS


@pytest.fixture
def empty_database(database_url):
    """A database created for the test, with nothing in it, dropped afterwards."""
    name = f"fresh_{uuid.uuid4().hex[:12]}"
    admin = psycopg.conninfo.make_conninfo(database_url, dbname="postgres")
    with psycopg.connect(admin, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    yield database_url.rsplit("/", 1)[0] + "/" + name  # the same server, the new database
    with psycopg.connect(admin, autocommit=True) as connection:
        connection.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))


def catalog(url: str) -> str:
    """The schema as the database reports it, one sorted line per object: tables and columns,
    constraints, indexes, triggers and functions (what `pg_dump --schema-only` would show)."""
    with psycopg.connect(url) as connection:
        lines = [f"column {t}.{c} {d} {'null' if n == 'YES' else 'not null'} default={x}"
                 for t, c, d, n, x in connection.execute(
                     "SELECT table_name, column_name, data_type, is_nullable, column_default "
                     "FROM information_schema.columns WHERE table_schema = 'public'")]
        lines += [f"constraint {t} {n} {d}" for t, n, d in connection.execute(
            "SELECT conrelid::regclass::text, conname, pg_get_constraintdef(oid) FROM pg_constraint "
            "WHERE connamespace = 'public'::regnamespace")]
        lines += [f"index {d}" for (d,) in connection.execute(
            "SELECT indexdef FROM pg_indexes WHERE schemaname = 'public'")]
        lines += [f"trigger {d}" for (d,) in connection.execute(
            "SELECT pg_get_triggerdef(t.oid) FROM pg_trigger t JOIN pg_class c ON c.oid = t.tgrelid "
            "WHERE c.relnamespace = 'public'::regnamespace AND NOT t.tgisinternal")]
        lines += [f"function {n}" for (n,) in connection.execute(
            "SELECT proname FROM pg_proc WHERE pronamespace = 'public'::regnamespace")]
    return "\n".join(sorted(lines)) + "\n"


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


# --- test_fresh_install -----------------------------------------------------------------------

def test_fresh_install(empty_database, tmp_path):
    """0001_baseline.sql on an empty database, with no earlier migration present; then the app
    starts and the smoke suite passes."""
    assert [m.path.name for m in migrations()][0] == "0001_baseline.sql"
    only_baseline = tmp_path / "migrations"
    only_baseline.mkdir()
    shutil.copy(MIGRATIONS_DIR / "0001_baseline.sql", only_baseline)

    # The baseline alone builds the schema, and it is the schema the code declares.
    database = Database(empty_database, pool_min=0, pool_max=2)
    assert migrate(database, directory=only_baseline) == [1]
    database.close()
    schema = catalog(empty_database)
    if os.environ.get("RESOLVELANE_UPDATE_SCHEMA_SNAPSHOT") == "1":
        SNAPSHOT.parent.mkdir(exist_ok=True)
        SNAPSHOT.write_text(schema)
    assert schema == SNAPSHOT.read_text(), "the baseline changed; released migrations are never edited"

    # The real migrate command on the same database applies whatever came after the baseline.
    env = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", ""), "RESOLVELANE_DATABASE_URL": empty_database,
           "RESOLVELANE_LOG_FORMAT": "json"}
    migrated = subprocess.run([sys.executable, "-m", "resolvelane.store", "migrate"], env=env, capture_output=True,
                              text=True, timeout=60)
    assert migrated.returncode == 0, migrated.stderr
    assert json.loads(migrated.stderr.strip().splitlines()[-1])["msg"].startswith("migrate_done")

    # The app starts on it (no scratch schema, migrations never run at start-up) ...
    port = free_port()
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "resolvelane.api:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT, env={**env, "RESOLVELANE_API_TOKENS": json.dumps(TOKENS), "RESOLVELANE_LOCAL_EMBEDDING_MODEL": "off",
                       "RESOLVELANE_ENVIRONMENT": "test", "RESOLVELANE_SERVICE": "api"},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(100):
            try:
                if httpx.get(f"{base}/health", timeout=1).status_code == 200:
                    break
            except httpx.TransportError:
                time.sleep(0.2)
        else:
            pytest.fail("the API did not start")
        smoke(base)
    finally:
        server.terminate()
        output, _ = server.communicate(timeout=20)
    lines = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    assert any(line["msg"].startswith(f"case_store schema_version={supported_version()}") for line in lines)


def smoke(base: str) -> None:
    """The smoke suite: sign-in, a chat turn, the agents' queue, a refund approved by a second
    agent and sent by the payment dispatcher, and the metrics."""
    def call(method, path, token, expect=200, **kwargs):
        response = httpx.request(method, base + path, headers={"Authorization": f"Bearer {token}"}, timeout=10,
                                 **kwargs)
        assert response.status_code == expect, (path, response.text)
        return response

    assert call("GET", "/api/v1/me", CUSTOMER).json()["role"] == "customer"
    response = httpx.post(base + "/api/v1/chat", json={"message": "One of my wraps is missing.",
                                                       "order_id": "demo-order-1001"},
                          headers={"Authorization": f"Bearer {CUSTOMER}", "Idempotency-Key": "fresh-install-1"},
                          timeout=10)
    assert response.status_code == 200 and len(response.headers["X-Trace-ID"]) == 32
    case_id = response.json()["case_id"]
    queue = call("GET", "/api/v1/support/cases?status=needs_review", AGENT).json()
    assert [entry["case_id"] for entry in queue["cases"]] == [case_id]
    refund = call("POST", f"/api/v1/support/cases/{case_id}/refunds", AGENT,
                  json={"items": [{"item_id": "item-1", "quantity": 1}], "include_delivery_fee": False,
                        "reason": "Restaurant confirmed"}).json()
    call("POST", f"/api/v1/support/refunds/{refund['refund_id']}/approval", AGENT, expect=403, json={"version": 1})
    call("POST", f"/api/v1/support/refunds/{refund['refund_id']}/approval", APPROVER, json={"version": 1})
    for _ in range(50):
        refunds = call("GET", f"/api/v1/cases/{case_id}", CUSTOMER).json()["refunds"]
        if refunds and refunds[0]["payment_status"] == "sent":
            break
        time.sleep(0.2)
    else:
        pytest.fail(f"the refund was not sent: {refunds}")
    metrics = call("GET", "/metrics", OPERATOR).text
    assert 'resolvelane_payments{status="succeeded"} 1.0' in metrics


# --- test_migration_lock_timeout -------------------------------------------------------------

# The release after this one: every real migration, then one more.
CURRENT = supported_version()
NEXT, AFTER_NEXT = CURRENT + 1, CURRENT + 2


def probe_migrations(tmp_path: Path) -> Path:
    directory = tmp_path / "migrations"
    directory.mkdir()
    for migration in migrations():
        shutil.copy(migration.path, directory)
    (directory / f"{NEXT:04d}_lock_probe.sql").write_text("ALTER TABLE cases ADD COLUMN lock_probe integer;\n")
    return directory


def column_exists(database: Database) -> bool:
    with database.connect() as connection:
        return connection.execute("SELECT count(*) AS n FROM information_schema.columns WHERE table_schema = %s "
                                  "AND table_name = 'cases' AND column_name = 'lock_probe'",
                                  (database.schema,)).fetchone()["n"] == 1


def test_migration_lock_timeout(scratch_database, tmp_path):
    """A migration behind a long transaction fails after 30 s instead of queuing; no lock is left behind."""
    directory = probe_migrations(tmp_path)
    timeout = Settings.from_env({}).migration_lock_timeout_s
    assert timeout == 30.0
    blocker = scratch_database.connect()
    blocker.execute("BEGIN")
    blocker.execute("SELECT count(*) FROM cases")  # holds ACCESS SHARE on cases until it ends
    started = time.monotonic()
    with pytest.raises(psycopg.errors.LockNotAvailable):
        migrate(scratch_database, lock_timeout_s=timeout, directory=directory)
    elapsed = time.monotonic() - started
    assert 29.5 <= elapsed < 40, elapsed

    with scratch_database.connect() as observer:
        assert applied_version(observer) == CURRENT
        left = observer.execute("SELECT count(*) AS n FROM pg_locks WHERE locktype = 'advisory' AND objid = %s",
                                (_advisory_key(scratch_database) & 0xFFFFFFFF,)).fetchone()["n"]
        waiting = observer.execute("SELECT count(*) AS n FROM pg_locks WHERE NOT granted").fetchone()["n"]
    assert (left, waiting) == (0, 0)
    assert not column_exists(scratch_database)
    assert blocker.execute("SELECT 1 AS ok").fetchone()["ok"] == 1  # the long transaction was not disturbed
    blocker.execute("COMMIT")
    blocker.close()

    assert migrate(scratch_database, directory=directory) == [NEXT]  # once the transaction ends, it applies
    assert column_exists(scratch_database)


def test_second_migrator_times_out_instead_of_queuing(scratch_database, tmp_path):
    directory = probe_migrations(tmp_path)
    with scratch_database.connect() as other:
        other.execute("SELECT pg_advisory_lock(%s)", (_advisory_key(scratch_database),))
        started = time.monotonic()
        with pytest.raises(psycopg.errors.LockNotAvailable):
            migrate(scratch_database, lock_timeout_s=1, directory=directory)
        assert time.monotonic() - started < 5
    assert not column_exists(scratch_database)


def test_migration_files_are_numbered_without_gaps(tmp_path):
    (tmp_path / "0001_a.sql").write_text("")
    (tmp_path / "0003_c.sql").write_text("")
    with pytest.raises(ValueError, match="without gaps"):
        migrations(tmp_path)


# --- a rolled-back image ------------------------------------------------------------------------

def test_rolled_back_image_migrates_nothing_on_a_schema_one_ahead(scratch_database, tmp_path):
    """The next release applied its migration and was rolled back: this image's migrate step succeeds
    without touching the schema, so the API and worker start on it (check_schema accepts k + 1)."""
    assert migrate(scratch_database, directory=probe_migrations(tmp_path)) == [NEXT]

    assert migrate(scratch_database) == []
    assert check_schema(scratch_database) == NEXT
    assert column_exists(scratch_database)


def test_schema_two_ahead_is_refused_by_migrate(scratch_database, tmp_path):
    directory = probe_migrations(tmp_path)
    (directory / f"{AFTER_NEXT:04d}_more.sql").write_text("ALTER TABLE cases ADD COLUMN more integer;\n")
    assert migrate(scratch_database, directory=directory) == [NEXT, AFTER_NEXT]

    with pytest.raises(SchemaMismatch, match=f"schema version {AFTER_NEXT}"):
        migrate(scratch_database)
