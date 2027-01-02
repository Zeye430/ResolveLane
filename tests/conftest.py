import os

import psycopg
import pytest
from psycopg import sql

# Keep tests offline and independent of the developer's shell. This runs before test modules
# import resolvelane.api, which builds a module-level application from the environment.
PROVIDER_SETTINGS = ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_MODEL",
                     "RESOLVELANE_EMBEDDING_API_KEY", "RESOLVELANE_EMBEDDING_BASE_URL",
                     "RESOLVELANE_EMBEDDING_MODEL", "RESOLVELANE_EMBEDDING_THRESHOLD",
                     "RESOLVELANE_EMBEDDING_MARGIN", "RESOLVELANE_LOCAL_EMBEDDING_THRESHOLD",
                     "RESOLVELANE_LOCAL_EMBEDDING_MARGIN", "RESOLVELANE_MODEL_CACHE_DIR",
                     "RESOLVELANE_MCP_CONFIG", "RESOLVELANE_SKILLS_DIR", "RESOLVELANE_PAYMENT_FAULTS",
                     "RESOLVELANE_MODEL_PRICES", "RESOLVELANE_JUDGE_API_KEY", "LANGFUSE_HOST",
                     "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "RESOLVELANE_API_DISPATCHES_PAYMENTS")
for _name in PROVIDER_SETTINGS:
    os.environ.pop(_name, None)
os.environ["RESOLVELANE_LOCAL_EMBEDDING_MODEL"] = "off"
# Tests run on Postgres only: a dedicated test database, RESOLVELANE_TEST_DATABASE_URL, on the
# compose postgres (docker compose up -d postgres) or CI's service container. Every store built
# without an explicit database gets an empty scratch schema of its own, dropped after the test.
TEST_DATABASE_URL = os.environ.get("RESOLVELANE_TEST_DATABASE_URL",
                                   "postgresql://resolvelane:resolvelane@localhost:5432/resolvelane_test")
os.environ["RESOLVELANE_DATABASE_URL"] = TEST_DATABASE_URL
os.environ["RESOLVELANE_DATABASE_SCRATCH"] = "true"
os.environ["RESOLVELANE_ENVIRONMENT"] = "test"
# Approved refunds stay in the outbox; tests send them explicitly with payments.send_due.
os.environ["RESOLVELANE_PAYMENTS"] = "paused"


def _ensure_test_database(url: str) -> None:
    info = psycopg.conninfo.conninfo_to_dict(url)
    name = info["dbname"]
    try:
        psycopg.connect(url, connect_timeout=5).close()
        return
    except psycopg.OperationalError as error:
        if "does not exist" not in str(error):
            raise pytest.UsageError(f"Postgres for tests is not reachable at {info.get('host')}:{info.get('port')} "
                                    f"({error}). Start it with `docker compose up -d postgres`, or set "
                                    "RESOLVELANE_TEST_DATABASE_URL.") from None
    admin = psycopg.conninfo.make_conninfo(url, dbname="postgres")
    with psycopg.connect(admin, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))


def pytest_configure(config):
    _ensure_test_database(TEST_DATABASE_URL)
    from resolvelane.store.db import drop_stale_scratch_schemas
    drop_stale_scratch_schemas(TEST_DATABASE_URL)


@pytest.fixture(autouse=True)
def offline_recognition(monkeypatch):
    """Without provider keys and with the local model off, the application uses keywords only."""
    for name in PROVIDER_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RESOLVELANE_LOCAL_EMBEDDING_MODEL", "off")
    monkeypatch.setenv("RESOLVELANE_DATABASE_URL", TEST_DATABASE_URL)
    monkeypatch.setenv("RESOLVELANE_DATABASE_SCRATCH", "true")
    monkeypatch.setenv("RESOLVELANE_PAYMENTS", "paused")


@pytest.fixture(autouse=True)
def close_scratch_databases():
    """Drop every scratch schema a test created, so none outlive it (v1: in-memory stores)."""
    yield
    from resolvelane.store.db import close_scratch_databases as close_all
    close_all()


@pytest.fixture
def scratch_database():
    """An empty, migrated database of the test's own, for tests that reopen a store on it."""
    from resolvelane.store import Database
    database = Database.scratch(TEST_DATABASE_URL)
    yield database
    database.close()


@pytest.fixture
def database_url():
    return TEST_DATABASE_URL


@pytest.fixture
def reopen():
    """Reopen a database with a new connection pool, as a process does after a restart."""
    from resolvelane.store import Database
    opened = []

    def _reopen(database):
        again = Database(database.url, schema=database.schema, pool_min=0, pool_max=4)
        opened.append(again)
        return again
    yield _reopen
    for database in opened:
        database.close()


@pytest.fixture
def open_transactions():
    """How many of a store's sessions are inside a transaction right now (v1 checked its lock)."""
    import psycopg

    def count(store) -> int:
        with psycopg.connect(store.database.url, autocommit=True) as connection:
            return connection.execute(
                "SELECT count(*) FROM pg_stat_activity WHERE application_name = %s "
                "AND state LIKE 'idle in transaction%%'", (store.database.application_name,)).fetchone()[0]
    return count


# Kafka for the consumer tests: CI's service container (RESOLVELANE_KAFKA_BOOTSTRAP_SERVERS) or the
# compose broker's host listener. Each test gets topics of its own.
TEST_KAFKA = (os.environ.get("RESOLVELANE_TEST_KAFKA_BOOTSTRAP_SERVERS")
              or os.environ.get("RESOLVELANE_KAFKA_BOOTSTRAP_SERVERS") or "127.0.0.1:9094")


@pytest.fixture(scope="session")
def kafka_bootstrap():
    from confluent_kafka.admin import AdminClient
    admin = AdminClient({"bootstrap.servers": TEST_KAFKA, "broker.address.family": "v4"})
    try:
        admin.list_topics(timeout=10)
    except Exception as error:
        pytest.fail(f"Kafka for tests is not reachable at {TEST_KAFKA} ({error}). Start it with "
                    "`docker compose up -d kafka`, or set RESOLVELANE_TEST_KAFKA_BOOTSTRAP_SERVERS.")
    # A fresh broker creates its offsets topic on first use and answers "coordinator load in
    # progress" meanwhile; wait for the group coordinator once, before any test relies on it.
    import time as _time
    from confluent_kafka import Consumer, KafkaException, TopicPartition
    warm = Consumer({"bootstrap.servers": TEST_KAFKA, "broker.address.family": "v4", "group.id": "pytest-warmup"})
    deadline = _time.monotonic() + 60
    while True:
        try:
            warm.committed([TopicPartition("__pytest_warmup", 0)], timeout=5)
            break
        except KafkaException:
            if _time.monotonic() > deadline:
                raise
            _time.sleep(1)
    warm.close()
    return TEST_KAFKA


@pytest.fixture
def kafka_topics(kafka_bootstrap):
    """A fresh order-events topic and its DLQ, one partition each, deleted afterwards."""
    import uuid as _uuid
    from confluent_kafka.admin import AdminClient, NewTopic
    admin = AdminClient({"bootstrap.servers": kafka_bootstrap, "broker.address.family": "v4"})
    name = f"order-events-test-{_uuid.uuid4().hex[:10]}"
    topics = (name, f"{name}.dlq")
    for future in admin.create_topics([NewTopic(topic, num_partitions=1, replication_factor=1)
                                       for topic in topics]).values():
        future.result(15)
    yield topics
    for future in admin.delete_topics(list(topics)).values():
        try:
            future.result(15)
        except Exception:
            pass
