"""The store's unit of work on Postgres: locks that hold across processes, snapshots, boundaries."""

import ast
import re
import threading
import time
from pathlib import Path

import anthropic
import psycopg
import pytest
from fastapi.testclient import TestClient

from resolvelane.domain.case import CaseMessage, CaseStatus, CaseSummary, MessageRole
from resolvelane.llm import LLMProvider
from resolvelane.memory import CaseSummarizer
from resolvelane.payments import send_due
from resolvelane.recognition import KeywordRecognizer
from resolvelane.refunds import RefundProposal
from resolvelane.resilience import CircuitBreaker
from resolvelane.services import support_desk
from resolvelane.services.support_chat import handle_message
from resolvelane.simulator import llm_sim
from resolvelane.simulator.fixtures import ORDERS
from resolvelane.simulator.order_source import InMemoryOrderSource
from resolvelane.simulator.payment_provider import SimulatedPaymentProvider
from resolvelane.store import CaseStore
from resolvelane.store.cases import case_key, order_key, receipt_key

SRC = Path(__file__).resolve().parent.parent / "src" / "resolvelane"
ORDERS_SOURCE = InMemoryOrderSource(ORDERS)


def llm_sim_provider() -> LLMProvider:
    client = anthropic.Anthropic(api_key="llm-sim", base_url="http://testserver",
                                 http_client=TestClient(llm_sim.create_service()), max_retries=0)
    return LLMProvider(client, "llm-sim-1", CircuitBreaker("llm-sim-store-test", 3, 30), "llm-sim")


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


CASE_TABLES = ("cases", "case_messages", "case_transitions", "case_summaries", "receipts", "refunds",
               "refund_versions", "payments",
               # P1: a case's workflows and what its inputs left behind
               "case_workflows", "workflow_events", "workflow_transitions", "workflow_ignored_events",
               "input_signals", "claim_forms")
WRITE_SQL = re.compile(r"\b(INSERT\s+INTO|UPDATE|DELETE\s+FROM)\s+(\w+)", re.IGNORECASE)


def _writes_case_tables(function: ast.AST) -> bool:
    return any(isinstance(node, ast.Constant) and isinstance(node.value, str)
               and any(table in CASE_TABLES for _, table in WRITE_SQL.findall(node.value))
               for node in ast.walk(function))


def _holds_write(function: ast.AST) -> bool:
    """A ``with self.write(...)`` statement in the function, or (in the store modules built on
    CaseStore) a call of ``require_case_lock``, which refuses to run outside write(case_key)."""
    return any(isinstance(node, ast.With) and any(
        isinstance(item.context_expr, ast.Call) and isinstance(item.context_expr.func, ast.Attribute)
        and item.context_expr.func.attr == "write" for item in node.items) for node in ast.walk(function)) or any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "require_case_lock"
        for node in ast.walk(function))


def test_case_writers_use_unit_of_work(scratch_database, monkeypatch):
    """Every write to a case table goes through store.write(case_key): the receipt, case and order
    advisory locks in that order, then SELECT ... FOR UPDATE on the case row (Appendix D, P0)."""
    # 1. Statically: no module outside the store writes case tables, and in the store every function
    # that does either holds write() itself or is only called from functions that hold it.
    outside = [str(path.relative_to(SRC)) for path in SRC.rglob("*.py")
               if path.parent.name != "store" and _writes_case_tables(ast.parse(path.read_text(encoding="utf-8")))]
    assert outside == []
    unguarded = []
    for path in sorted((SRC / "store").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        functions = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        callers = {name: [caller for caller, body in functions.items() if caller != name and any(
            isinstance(node, ast.Attribute) and node.attr == name for node in ast.walk(body))] for name in functions}
        unguarded += [f"{path.name}:{name}" for name, body in functions.items()
                      if _writes_case_tables(body) and not _holds_write(body)
                      and not (callers[name] and all(_holds_write(functions[caller]) for caller in callers[name]))]
    assert unguarded == []

    # 2. At run time: through a chat turn, a support reply, a refund approved and paid, and a
    # summary, every connection opened for writing belongs to a unit of work holding a case lock.
    store = CaseStore(scratch_database)
    real_connection = CaseStore._connection
    checks = []

    def checked(self, writes: bool = False):
        if writes:
            unit = self._unit.get()
            checks.append(unit is not None and any(key[0] == "1-case" for key in unit.locked))
        return real_connection(self, writes)

    monkeypatch.setattr(CaseStore, "_connection", checked)
    turn = handle_message(store, ORDERS_SOURCE, KeywordRecognizer(), "demo-customer-101",
                          "One of my wraps is missing.", order_id="demo-order-1001", idempotency_key="key-1")
    support_desk.reply(store, "demo-agent-301", turn.case_id, "Sorry about that, looking into it.")
    refund = support_desk.propose_refund(store, ORDERS_SOURCE, "demo-agent-301", turn.case_id,
                                         RefundProposal((("item-1", 1),), False, "Missing wrap"))
    support_desk.approve_refund(store, ORDERS_SOURCE, "demo-agent-302", refund.refund_id, 1)
    assert send_due(store, SimulatedPaymentProvider()) == 1
    case = store.get(turn.case_id)
    case.messages += [CaseMessage(MessageRole.CUSTOMER, f"Message {n}", store.clock()) for n in range(12)]
    store.commit(case)
    assert CaseSummarizer(llm_sim_provider(), store).summarize(turn.case_id) is not None
    assert checks and all(checks), checks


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
