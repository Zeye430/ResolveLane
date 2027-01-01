"""Bounded waits: a unit of work waits a short time for a lock, then gives up with StoreBusy (503
with Retry-After over HTTP); a session left idle inside a transaction is ended by the server."""

import threading
import time

import psycopg
import pytest
from fastapi.testclient import TestClient

from resolvelane.access import TokenRegistry
from resolvelane.api import create_app
from resolvelane.settings import Settings
from resolvelane.store import CaseStore, Database, StoreBusy
from resolvelane.store.cases import case_key

# Invented tokens for fictional principals.
TOKENS = {"busy-test-token-customer-101-xxx": {"subject_id": "demo-customer-101", "role": "customer"},
          "busy-test-token-agent-301-xxxxxx": {"subject_id": "demo-agent-301", "role": "support_agent"}}
CUSTOMER, AGENT = ({"Authorization": f"Bearer {token}"} for token in TOKENS)


def test_settings_bound_lock_waits_and_idle_transactions_by_default():
    settings = Settings.from_env({})
    assert settings.database_lock_timeout_s == 5.0
    assert settings.database_idle_in_transaction_timeout_s == 60.0
    parsed = Settings.from_env({"RESOLVELANE_DATABASE_LOCK_TIMEOUT_S": "0.5",
                                "RESOLVELANE_DATABASE_IDLE_IN_TRANSACTION_TIMEOUT_S": "2"})
    assert (parsed.database_lock_timeout_s, parsed.database_idle_in_transaction_timeout_s) == (0.5, 2.0)


def hold(database: Database, key, inside: threading.Event, release: threading.Event) -> threading.Thread:
    """Another process holding a case's lock until released."""
    def holder():
        store = CaseStore(Database(database.url, schema=database.schema, pool_min=0, pool_max=1))
        with store.write(key):
            inside.set()
            release.wait(10)
        store.database.close()

    thread = threading.Thread(target=holder)
    thread.start()
    assert inside.wait(5)
    return thread


def test_a_write_gives_up_after_the_lock_timeout(database_url):
    database = Database.scratch(database_url, lock_timeout_s=0.5)
    store = CaseStore(database)
    inside, release = threading.Event(), threading.Event()
    thread = hold(database, case_key("case-held"), inside, release)
    started = time.monotonic()
    with pytest.raises(StoreBusy):
        with store.write(case_key("case-held")):
            pass
    assert 0.4 <= time.monotonic() - started < 2
    release.set()
    thread.join()
    with store.write(case_key("case-held")):  # once released, the case can be written again
        pass


def test_a_busy_case_is_503_with_retry_after_over_http(database_url):
    database = Database.scratch(database_url, lock_timeout_s=0.5)
    store = CaseStore(database)
    client = TestClient(create_app(TokenRegistry(TOKENS), case_store=store))
    case_id = client.post("/api/v1/chat", json={"message": "One of my wraps is missing",
                                                "order_id": "demo-order-1001"}, headers=CUSTOMER).json()["case_id"]
    messages = len(store.get(case_id).messages)
    inside, release = threading.Event(), threading.Event()
    thread = hold(database, case_key(case_id), inside, release)
    response = client.post(f"/api/v1/support/cases/{case_id}/messages", json={"text": "Looking into it"},
                           headers=AGENT)
    release.set()
    thread.join()
    assert response.status_code == 503, response.text
    assert int(response.headers["Retry-After"]) >= 1
    assert len(store.get(case_id).messages) == messages  # nothing of the refused request was written


def test_waiters_for_a_held_case_do_not_starve_other_cases(database_url):
    """Each waiter holds a pooled connection; with bounded waits they give them back, so a write to
    another case in the same process still gets a connection."""
    database = Database.scratch(database_url, lock_timeout_s=0.5)
    database = Database(database.url, schema=database.schema, pool_min=0, pool_max=2, connect_timeout_s=3,
                        lock_timeout_s=0.5)
    store = CaseStore(database)
    inside, release = threading.Event(), threading.Event()
    thread = hold(database, case_key("case-held"), inside, release)
    outcomes = []

    def waiter():
        try:
            with store.write(case_key("case-held")):
                outcomes.append("wrote")
        except StoreBusy:
            outcomes.append("busy")

    waiters = [threading.Thread(target=waiter) for _ in range(4)]
    for item in waiters:
        item.start()
    time.sleep(0.1)
    started = time.monotonic()
    with store.write(case_key("case-other")):
        pass
    assert time.monotonic() - started < 2.5
    for item in waiters:
        item.join()
    release.set()
    thread.join()
    database.close()
    assert "wrote" not in outcomes


def test_a_pooled_session_idle_in_a_transaction_is_ended(database_url):
    database = Database.scratch(database_url, idle_in_transaction_timeout_s=0.5)
    with database.connection() as connection:
        assert connection.execute("SHOW idle_in_transaction_session_timeout").fetchone()[
            "idle_in_transaction_session_timeout"] == "500ms"
    with pytest.raises(psycopg.Error):  # IdleInTransactionSessionTimeout, or the closed connection
        with database.connection() as connection, connection.transaction():
            connection.execute("SELECT 1")
            time.sleep(1.5)  # a unit of work that stopped doing anything
            connection.execute("SELECT 1")
    with database.connection() as connection:  # the pool replaced the ended session
        assert connection.execute("SELECT 1 AS ok").fetchone()["ok"] == 1


def test_a_summary_of_a_busy_case_is_left_for_a_later_message(database_url):
    from resolvelane.domain.case import CaseMessage, MessageRole
    from resolvelane.memory import CaseSummarizer
    from test_store import llm_sim_provider

    database = Database.scratch(database_url, lock_timeout_s=0.5)
    store = CaseStore(database)
    case = store.new_case("demo-customer-101")
    case.messages += [CaseMessage(MessageRole.CUSTOMER, f"Message {n}", store.clock()) for n in range(12)]
    store.commit(case)
    inside, release = threading.Event(), threading.Event()
    thread = hold(database, case_key(case.case_id), inside, release)
    try:
        assert CaseSummarizer(llm_sim_provider(), store).summarize(case.case_id) is None
    finally:
        release.set()
        thread.join()
    assert store.summary(case.case_id) is None
    assert CaseSummarizer(llm_sim_provider(), store).summarize(case.case_id) is not None  # the next try works


def test_a_locked_case_skips_its_payment_and_the_pass_goes_on(database_url):
    from resolvelane.payments import send_due
    from resolvelane.refunds import RefundProposal
    from resolvelane.services import support_desk
    from resolvelane.simulator.fixtures import ORDERS
    from resolvelane.simulator.order_source import InMemoryOrderSource
    from resolvelane.simulator.payment_provider import SimulatedPaymentProvider

    database = Database.scratch(database_url, lock_timeout_s=0.5)
    store = CaseStore(database)
    for item in ("item-1", "item-2"):
        case = store.new_case("demo-customer-101")
        case.order_id = "demo-order-1001"
        store.commit(case)
        refund = support_desk.propose_refund(store, InMemoryOrderSource(ORDERS), "demo-agent-301", case.case_id,
                                             RefundProposal(((item, 1),), False, "Missing"))
        support_desk.approve_refund(store, InMemoryOrderSource(ORDERS), "demo-agent-302", refund.refund_id, 1)
    (locked, _), (free, _) = store.due_payments(store.clock(), 20)
    inside, release = threading.Event(), threading.Event()
    thread = hold(database, case_key(locked), inside, release)
    provider = SimulatedPaymentProvider()
    try:
        assert send_due(store, provider) == 1
    finally:
        release.set()
        thread.join()
    status = {case_id: store.get(case_id).refunds[0].payment.status.value for case_id in (locked, free)}
    assert status == {locked: "pending", free: "succeeded"} and provider.create_calls == 1
    assert send_due(store, provider) == 1  # the skipped payment is sent on the next pass
    assert store.get(locked).refunds[0].payment.status.value == "succeeded"
