"""The store's unit of work on Postgres: locks that hold across processes, snapshots, boundaries."""

import ast
import threading
import time
from pathlib import Path

import psycopg
import pytest

from resolvelane.domain.case import CaseMessage, CaseStatus, CaseSummary, MessageRole
from resolvelane.payments import send_due
from resolvelane.refunds import RefundProposal
from resolvelane.services import support_desk
from resolvelane.simulator.fixtures import ORDERS
from resolvelane.simulator.order_source import InMemoryOrderSource
from resolvelane.simulator.payment_provider import SimulatedPaymentProvider
from resolvelane.store import CaseStore
from resolvelane.store.cases import case_key, order_key, receipt_key

SRC = Path(__file__).resolve().parent.parent / "src" / "resolvelane"
ORDERS_SOURCE = InMemoryOrderSource(ORDERS)


def two_processes(scratch_database, reopen):
    """Two stores with pools of their own on one database, as two API or worker processes."""
    return CaseStore(scratch_database), CaseStore(reopen(scratch_database))


def test_writes_to_one_case_take_turns_across_processes(scratch_database, reopen):
    first, second = two_processes(scratch_database, reopen)
    case = first.new_case("demo-customer-101")
    first.commit(case)
    inside, order = threading.Event(), []

    def slow_writer():
        with first.write(case_key(case.case_id)):
            inside.set()
            time.sleep(0.5)
            order.append("first")

    thread = threading.Thread(target=slow_writer)
    thread.start()
    inside.wait(5)
    started = time.perf_counter()
    with second.write(case_key(case.case_id)):
        order.append("second")
        waited = time.perf_counter() - started
    thread.join()
    assert order == ["first", "second"] and waited >= 0.3


def test_writes_to_different_cases_do_not_wait(scratch_database, reopen):
    first, second = two_processes(scratch_database, reopen)
    inside, release = threading.Event(), threading.Event()

    def holder():
        with first.write(case_key("case-a")):
            inside.set()
            release.wait(5)

    thread = threading.Thread(target=holder)
    thread.start()
    inside.wait(5)
    started = time.perf_counter()
    with second.write(case_key("case-b")):
        pass
    assert time.perf_counter() - started < 0.3
    release.set()
    thread.join()


def test_a_failed_unit_of_work_writes_nothing(scratch_database):
    store = CaseStore(scratch_database)
    case = store.new_case("demo-customer-101")
    with pytest.raises(RuntimeError):
        with store.write(case_key(case.case_id)):
            store.commit(case)
            assert store.get(case.case_id) is not None  # visible inside its own transaction
            raise RuntimeError("crash before the end of the unit")
    assert store.get(case.case_id) is None


def test_nested_writes_join_one_transaction(scratch_database):
    store = CaseStore(scratch_database)
    case = store.new_case("demo-customer-101")
    with store.write(receipt_key("demo-customer-101", "key-1")):
        assert store.in_unit_of_work()
        store.commit(case)  # commit() opens write(case_key) inside: it joins, it does not commit early
        case.messages.append(CaseMessage(MessageRole.CUSTOMER, "Hello", store.clock()))
        store.commit(case)
    assert not store.in_unit_of_work()
    assert len(store.get(case.case_id).messages) == 1


def test_read_is_a_snapshot_and_refuses_writes(scratch_database, reopen):
    store, other = two_processes(scratch_database, reopen)
    case = store.new_case("demo-customer-101")
    store.commit(case)
    with store.read():
        assert store.get(case.case_id).status is CaseStatus.OPEN
        changed = other.get(case.case_id)
        changed.status = CaseStatus.NEEDS_REVIEW
        other.commit(changed)
        assert store.get(case.case_id).status is CaseStatus.OPEN  # the snapshot does not move
        with pytest.raises(RuntimeError, match="read"):
            store.commit(case)
    assert store.get(case.case_id).status is CaseStatus.NEEDS_REVIEW


def test_lock_needs_an_open_write(scratch_database):
    store = CaseStore(scratch_database)
    with pytest.raises(RuntimeError, match="write"):
        store.lock(order_key("demo-order-1001"))


def test_duplicate_summary_inside_a_unit_of_work_keeps_the_unit(scratch_database):
    store = CaseStore(scratch_database)
    case = store.new_case("demo-customer-101")
    store.commit(case)
    summary = CaseSummary("Earlier: a missing wrap.", 4, 1, store.clock())
    with store.write(case_key(case.case_id)):
        assert store.save_summary(case.case_id, summary)
        assert not store.save_summary(case.case_id, summary)  # a savepoint, not an aborted transaction
        store.commit(case)
    assert store.summary(case.case_id) == summary


def test_two_workers_send_a_payment_once(scratch_database, reopen):
    """Two worker processes polling at once: the claim in a unit of work lets only one send."""
    first, second = two_processes(scratch_database, reopen)
    case = first.new_case("demo-customer-101")
    case.order_id = "demo-order-1001"
    first.commit(case)
    refund = support_desk.propose_refund(first, ORDERS_SOURCE, "demo-agent-301", case.case_id,
                                         RefundProposal((("item-1", 1),), False, "Missing wrap"))
    support_desk.approve_refund(first, ORDERS_SOURCE, "demo-agent-302", refund.refund_id, 1)

    class SlowProvider(SimulatedPaymentProvider):
        def create_refund(self, *args):
            time.sleep(0.3)
            return super().create_refund(*args)

    provider = SlowProvider()  # one provider, as payment-sim is for every worker
    barrier = threading.Barrier(2)

    def worker(store):
        barrier.wait(5)
        send_due(store, provider)

    threads = [threading.Thread(target=worker, args=(store,)) for store in (first, second)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert provider.create_calls == 1
    payment = first.get(case.case_id).refunds[0].payment
    assert payment.status.value == "succeeded" and payment.attempts == 1


def test_two_processes_cannot_approve_refunds_beyond_the_order_cap(scratch_database, reopen, monkeypatch):
    """Two agents approve refunds of the same wraps in two cases of one order at the same moment.
    The order lock makes the second approval price against the first: one is approved, one conflicts."""
    first, second = two_processes(scratch_database, reopen)
    both_wraps = RefundProposal((("item-1", 2),), False, "Both wraps missing")
    refunds = []
    for _ in range(2):
        case = first.new_case("demo-customer-101")
        case.order_id = "demo-order-1001"
        first.commit(case)
        refunds.append(support_desk.propose_refund(first, ORDERS_SOURCE, "demo-agent-301", case.case_id, both_wraps))

    real_price = support_desk.price_refund

    def price_then_pause(*args):
        priced = real_price(*args)
        time.sleep(0.5)  # the other approval runs now: without the order lock it prices the same cap
        return priced

    monkeypatch.setattr(support_desk, "price_refund", price_then_pause)
    barrier, outcomes = threading.Barrier(2), []

    def approve(store, refund):
        barrier.wait(5)
        try:
            support_desk.approve_refund(store, ORDERS_SOURCE, "demo-agent-302", refund.refund_id, 1)
            outcomes.append("approved")
        except support_desk.RefundConflict:
            outcomes.append("conflict")

    threads = [threading.Thread(target=approve, args=pair) for pair in zip((first, second), refunds)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(outcomes) == ["approved", "conflict"]
    assert sum(line.quantity for refund in first.approved_refunds("demo-order-1001")
               for line in refund.lines) == 2


def test_write_also_locks_the_case_row(scratch_database):
    """Code that locks the case row with SELECT ... FOR UPDATE (the design's wording) and write()
    exclude each other, in both directions."""
    store = CaseStore(scratch_database)
    case = store.new_case("demo-customer-101")
    store.commit(case)
    row_lock = "SELECT case_id FROM cases WHERE case_id = %s FOR UPDATE NOWAIT"

    with store.write(case_key(case.case_id)), scratch_database.connect() as other:
        with pytest.raises(psycopg.errors.LockNotAvailable):
            other.execute(row_lock, (case.case_id,))

    with scratch_database.connect() as other:
        other.execute("BEGIN")
        other.execute(row_lock, (case.case_id,))
        inside, order = threading.Event(), []

        def writer():
            inside.set()
            with store.write(case_key(case.case_id)):
                order.append("write")

        thread = threading.Thread(target=writer)
        thread.start()
        inside.wait(5)
        time.sleep(0.3)
        order.append("row lock released")
        other.execute("COMMIT")
        thread.join(5)
    assert order == ["row lock released", "write"]


def test_sql_drivers_are_imported_only_in_the_store():
    offenders = []
    for path in SRC.rglob("*.py"):
        if path.parent.name == "store" and path.parent.parent == SRC:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            if any(name.split(".")[0] in ("psycopg", "psycopg_pool", "sqlite3") for name in names):
                offenders.append(str(path.relative_to(SRC)))
    assert offenders == []


def test_infrastructure_modules_read_configuration_only_through_settings():
    for name in ("store/db.py", "store/cases.py", "store/migrate.py", "store/__main__.py", "logs.py", "tracing.py",
                 "worker/__main__.py"):
        tree = ast.parse((SRC / name).read_text(encoding="utf-8"))
        uses = [node for node in ast.walk(tree)
                if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv")]
        assert uses == [], name


def test_a_trigger_error_is_an_integrity_error(scratch_database):
    with scratch_database.connect() as db:
        db.execute("INSERT INTO cases VALUES ('c', 'x', now(), NULL, 'open', '[]', '[]', '[]', now())")
        db.execute("INSERT INTO refunds VALUES ('r', 'c', 'o', 'USD', now(), 'approved', 1, now(), 'a', '')")
        with pytest.raises(psycopg.IntegrityError, match="a decided refund cannot change"):
            db.execute("UPDATE refunds SET decision_note = 'changed' WHERE refund_id = 'r'")
