"""Cases, their messages, refunds, payments and request receipts, in Postgres.

A case and the receipt for the request that changed it are written in one transaction: after a
crash either both exist or neither does, so a retried request is either replayed or handled
again, never applied twice.

**The unit of work.** A read-modify-write runs inside ``write(*keys)``: one transaction on one
connection, holding a transaction-scoped advisory lock for each key, such as ``case_key(id)``.
Every store method called inside it, in the same thread, uses that transaction, so the reads,
the checks and the commit see and write one consistent state, and two processes working on the
same case take turns. ``read()`` gives a consistent snapshot without locks. Outside both, each
method runs in a short transaction of its own.

Locks are taken in this order, never the reverse, so units of work cannot deadlock: receipt
keys, then case keys, then order keys. Within one call the keys are sorted. A case key also locks
the case's row (``SELECT ... FOR UPDATE``) when it exists, so a writer that locks the row directly
and one that goes through ``write()`` still take turns.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone

import psycopg
from psycopg.types.json import Jsonb

from resolvelane.domain.case import (Case, CaseMessage, CaseStatus, CaseSummary, CaseTransition, EarlierCase, Issue,
                                     MessageRole, ModelUsage, ReplyTrace, ToolCall)
from resolvelane.domain.knowledge import Citation
from resolvelane.domain.refund import Payment, PaymentStatus, Refund, RefundLine, RefundStatus, RefundVersion
from resolvelane.settings import Settings
from resolvelane.store.db import Database, StoreBusy
from resolvelane.store.migrate import check_schema

logger = logging.getLogger("resolvelane.case_store")

LockKey = tuple[str, ...]


def receipt_key(actor_id: str, idempotency_key: str) -> LockKey:
    return ("0-receipt", actor_id, idempotency_key)


def case_key(case_id: str) -> LockKey:
    return ("1-case", case_id)


def order_key(order_id: str) -> LockKey:
    return ("2-order", order_id)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _timestamp(value: datetime) -> str:
    # One fixed format in UTC, for cursors.
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _utc(value: datetime | None) -> datetime | None:
    return value.astimezone(timezone.utc) if value is not None else None


def _trace_json(trace: ReplyTrace | None) -> Jsonb | None:
    if trace is None:
        return None
    return Jsonb({**asdict(trace), "issues": [issue.value for issue in trace.issues]})


def _trace(data: dict | None) -> ReplyTrace | None:
    if data is None:
        return None
    usage = data.get("usage")
    return ReplyTrace(**{**data, "issues": tuple(Issue(value) for value in data["issues"]),
                         "tools": tuple(ToolCall(**call) for call in data["tools"]),
                         "skills": tuple(data["skills"]),
                         "usage": ModelUsage(**usage) if usage else None})


@dataclass(frozen=True)
class Receipt:
    """The response to a request sent with an idempotency key, returned again on a retry."""
    customer_id: str
    idempotency_key: str
    fingerprint: str  # identifies the request body, so a reused key with another body is caught
    response: str     # JSON, written and read by the support chat service
    created_at: datetime


@dataclass(frozen=True)
class QueueEntry:
    case_id: str
    customer_id: str
    order_id: str | None
    status: CaseStatus
    issues: tuple[Issue, ...]
    review_notes: tuple[str, ...]
    waiting_since: datetime
    position: str  # the stored timestamp, for the next page's cursor
    message_count: int


class _Unit:
    def __init__(self, connection: psycopg.Connection, writes: bool):
        self.connection = connection
        self.writes = writes
        self.locked: set[LockKey] = set()


class CaseStore:
    # How long a retry with the same idempotency key is answered from its receipt.
    RECEIPT_RETENTION = timedelta(hours=24)

    def __init__(self, database: Database | None = None, clock: Callable[[], datetime] = _utc_now):
        """A store on ``database``. Without one, a scratch database on the configured server: an
        empty private schema, dropped on close (v1's in-memory store; for tests and evaluation)."""
        self.owns_database = database is None
        self.database = database if database is not None else Database.scratch(Settings.from_env().database_url)
        self.clock = clock
        self._unit: ContextVar[_Unit | None] = ContextVar(f"case_store_unit_{id(self)}", default=None)
        try:
            self.schema_version = check_schema(self.database)
        except BaseException:
            if self.owns_database:
                self.database.close()
            raise

    def close(self) -> None:
        if self.owns_database:
            self.database.close()

    # --- units of work ---------------------------------------------------------------

    @contextmanager
    def write(self, *keys: LockKey) -> Iterator[None]:
        """A transaction holding an advisory lock per key until it commits or rolls back.
        Nested inside another unit of work of this store, it joins that one."""
        current = self._unit.get()
        if current is not None:
            if not current.writes:
                raise RuntimeError("a write cannot start inside read(); use write() for the whole unit")
            self._lock(current, keys)
            yield
            return
        try:
            with self.database.connection() as connection, connection.transaction():
                # Every lock wait in the unit (these keys, lock() later, row locks) is bounded.
                connection.execute(f"SET LOCAL lock_timeout = '{int(self.database.lock_timeout_s * 1000)}ms'")
                unit = _Unit(connection, writes=True)
                token = self._unit.set(unit)
                try:
                    self._lock(unit, keys)
                    yield
                finally:
                    self._unit.reset(token)
        except psycopg.errors.LockNotAvailable as error:
            raise StoreBusy("another request is changing this case; retry shortly") from error

    @contextmanager
    def read(self) -> Iterator[None]:
        """A consistent, read-only snapshot for several reads. Joins an open unit of work."""
        if self._unit.get() is not None:
            yield
            return
        with self.database.connection() as connection, connection.transaction():
            connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            token = self._unit.set(_Unit(connection, writes=False))
            try:
                yield
            finally:
                self._unit.reset(token)

    def in_unit_of_work(self) -> bool:
        """True while this thread has a transaction of this store open."""
        return self._unit.get() is not None

    def require_case_lock(self, case_id: str) -> None:
        """Refuse to go on unless this thread's open write() unit holds the case's lock: every write to
        a case's rows, in any store module, happens inside write(case_key(case_id))."""
        unit = self._unit.get()
        if unit is None or not unit.writes or case_key(case_id) not in unit.locked:
            raise RuntimeError(f"writing case {case_id} needs write(case_key({case_id!r})) open in this thread")

    def lock(self, *keys: LockKey) -> None:
        """Take more locks in the open write unit of work (later in the lock order only)."""
        unit = self._unit.get()
        if unit is None or not unit.writes:
            raise RuntimeError("lock() needs an open write() unit of work")
        self._lock(unit, keys)

    def _lock(self, unit: _Unit, keys: tuple[LockKey, ...]) -> None:
        for key in sorted(set(keys) - unit.locked):
            text = "\x1f".join((self.database.schema or "", *key))
            unit.connection.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (text,))
            if key[0] == "1-case":
                # The row too, once it exists, so code that locks the case row with SELECT ... FOR UPDATE
                # and code that uses write() exclude each other.
                unit.connection.execute("SELECT 1 FROM cases WHERE case_id = %s FOR UPDATE", (key[1],))
            unit.locked.add(key)

    @contextmanager
    def _connection(self, writes: bool = False) -> Iterator[psycopg.Connection]:
        unit = self._unit.get()
        if unit is not None:
            if writes and not unit.writes:
                raise RuntimeError("cannot write inside read()")
            yield unit.connection
            return
        with self.database.connection() as connection, connection.transaction():
            yield connection

    # --- cases -----------------------------------------------------------------

    def new_case(self, customer_id: str) -> Case:
        """A new case, stored by the first commit."""
        now = self.clock()
        return Case(case_id=f"case-{uuid.uuid4().hex}", customer_id=customer_id, created_at=now,
                    status_changed_at=now)

    def get(self, case_id: str) -> Case | None:
        """A copy of the stored case; changes to it are kept only by commit."""
        with self.read(), self._connection() as db:
            row = db.execute("SELECT * FROM cases WHERE case_id = %s", (case_id,)).fetchone()
            if row is None:
                return None
            messages = db.execute("SELECT * FROM case_messages WHERE case_id = %s ORDER BY seq",
                                  (case_id,)).fetchall()
            transitions = db.execute("SELECT * FROM case_transitions WHERE case_id = %s ORDER BY seq",
                                     (case_id,)).fetchall()
            refunds = db.execute("SELECT * FROM refunds WHERE case_id = %s ORDER BY created_at, refund_id",
                                 (case_id,)).fetchall()
            versions = db.execute(
                "SELECT v.* FROM refund_versions v JOIN refunds r ON r.refund_id = v.refund_id "
                "WHERE r.case_id = %s ORDER BY v.refund_id, v.version", (case_id,)).fetchall()
            payments = {item["refund_id"]: item for item in db.execute(
                "SELECT * FROM payments WHERE case_id = %s", (case_id,)).fetchall()}
        return Case(
            case_id=row["case_id"], customer_id=row["customer_id"], created_at=_utc(row["created_at"]),
            order_id=row["order_id"], status=CaseStatus(row["status"]),
            issues=[Issue(value) for value in row["issues"]],
            pending_issues=[Issue(value) for value in row["pending_issues"]],
            messages=[CaseMessage(MessageRole(message["role"]), message["text"], _utc(message["sent_at"]),
                                  tuple(Citation(**citation) for citation in message["citations"]),
                                  message["author_id"], _trace(message["trace"]))
                      for message in messages],
            review_notes=list(row["review_notes"]),
            status_changed_at=_utc(row["status_changed_at"]),
            transitions=[CaseTransition(_utc(item["at"]), CaseStatus(item["from_status"]),
                                        CaseStatus(item["to_status"]), item["actor_role"], item["actor_id"],
                                        item["note"]) for item in transitions],
            refunds=[_refund(item, [version for version in versions if version["refund_id"] == item["refund_id"]],
                             payments.get(item["refund_id"])) for item in refunds],
        )

    def commit(self, case: Case, receipt: Receipt | None = None) -> None:
        """Store the case, its new messages and the request's receipt in one transaction.

        Messages are append-only: those already stored are kept as they are.
        """
        with self.write(case_key(case.case_id)), self._connection(writes=True) as db:
            db.execute(
                """INSERT INTO cases (case_id, customer_id, created_at, order_id, status, issues,
                                      pending_issues, review_notes, status_changed_at)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT (case_id) DO UPDATE SET order_id = excluded.order_id, status = excluded.status,
                       issues = excluded.issues, pending_issues = excluded.pending_issues,
                       review_notes = excluded.review_notes, status_changed_at = excluded.status_changed_at""",
                (case.case_id, case.customer_id, case.created_at, case.order_id, case.status.value,
                 Jsonb([issue.value for issue in case.issues]),
                 Jsonb([issue.value for issue in case.pending_issues]), Jsonb(list(case.review_notes)),
                 case.waiting_since))
            stored = db.execute("SELECT count(*) AS n FROM case_messages WHERE case_id = %s",
                                (case.case_id,)).fetchone()["n"]
            new_messages = [(case.case_id, seq, message.role.value, message.text, message.sent_at,
                             Jsonb([vars(citation) for citation in message.citations]), message.author_id,
                             _trace_json(message.trace))
                            for seq, message in enumerate(case.messages[stored:], start=stored)]
            if new_messages:
                with db.cursor() as cursor:
                    cursor.executemany(
                        "INSERT INTO case_messages (case_id, seq, role, text, sent_at, citations, author_id, trace) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)", new_messages)
            recorded = db.execute("SELECT count(*) AS n FROM case_transitions WHERE case_id = %s",
                                  (case.case_id,)).fetchone()["n"]
            new_transitions = [(case.case_id, seq, item.at, item.from_status.value, item.to_status.value,
                                item.actor_role, item.actor_id, item.note)
                               for seq, item in enumerate(case.transitions[recorded:], start=recorded)]
            if new_transitions:
                with db.cursor() as cursor:
                    cursor.executemany(
                        "INSERT INTO case_transitions (case_id, seq, at, from_status, to_status, actor_role, "
                        "actor_id, note) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)", new_transitions)
            for refund in case.refunds:
                self._write_refund(db, refund)
            if receipt is not None:
                db.execute("DELETE FROM receipts WHERE created_at < %s", (self.clock() - self.RECEIPT_RETENTION,))
                db.execute("INSERT INTO receipts (customer_id, idempotency_key, fingerprint, response, created_at) "
                           "VALUES (%s, %s, %s, %s, %s)",
                           (receipt.customer_id, receipt.idempotency_key, receipt.fingerprint, receipt.response,
                            receipt.created_at))

    @staticmethod
    def _write_refund(db: psycopg.Connection, refund: Refund) -> None:
        # Only an undecided refund is updated; a decided one is final (and a trigger enforces it).
        db.execute(
            """INSERT INTO refunds (refund_id, case_id, order_id, currency, created_at, status, decided_version,
                                    decided_at, decided_by, decision_note)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (refund_id) DO UPDATE SET status = excluded.status,
                   decided_version = excluded.decided_version, decided_at = excluded.decided_at,
                   decided_by = excluded.decided_by, decision_note = excluded.decision_note
               WHERE refunds.status = 'proposed'""",
            (refund.refund_id, refund.case_id, refund.order_id, refund.currency, refund.created_at,
             refund.status.value, refund.decided_version, refund.decided_at, refund.decided_by,
             refund.decision_note))
        stored = db.execute("SELECT count(*) AS n FROM refund_versions WHERE refund_id = %s",
                            (refund.refund_id,)).fetchone()["n"]
        new_versions = [(refund.refund_id, version.version, Jsonb([vars(line) for line in version.lines]),
                         version.delivery_fee_minor, version.amount_minor, version.reason, version.author_role,
                         version.author_id, version.created_at) for version in refund.versions[stored:]]
        if new_versions:
            with db.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO refund_versions (refund_id, version, lines, delivery_fee_minor, amount_minor, "
                    "reason, author_role, author_id, created_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    new_versions)
        payment = refund.payment
        if payment is not None:
            # A completed payment is final; only one still in progress is updated.
            db.execute(
                """INSERT INTO payments (payment_id, refund_id, case_id, amount_minor, currency, created_at, status,
                                         attempts, next_attempt_at, provider_refund_id, last_error, completed_at)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT (payment_id) DO UPDATE SET status = excluded.status, attempts = excluded.attempts,
                       next_attempt_at = excluded.next_attempt_at, provider_refund_id = excluded.provider_refund_id,
                       last_error = excluded.last_error, completed_at = excluded.completed_at
                   WHERE payments.status NOT IN ('succeeded', 'failed')""",
                (payment.payment_id, refund.refund_id, refund.case_id, payment.amount_minor, payment.currency,
                 payment.created_at, payment.status.value, payment.attempts, payment.next_attempt_at,
                 payment.provider_refund_id, payment.last_error, payment.completed_at))

    def queue(self, status: CaseStatus, limit: int, after: tuple[datetime, str] | None = None) -> list[QueueEntry]:
        """Cases in a status, longest waiting first. ``after`` is the (waiting since, case ID)
        of the last entry of the previous page; the time is a QueueEntry.position, parsed."""
        since = after[0] if after else datetime.min.replace(tzinfo=timezone.utc)
        case_id = after[1] if after else ""
        with self._connection() as db:
            rows = db.execute(
                """SELECT c.case_id, c.customer_id, c.order_id, c.status, c.issues, c.review_notes,
                          c.status_changed_at, count(m.seq) AS message_count
                   FROM cases c LEFT JOIN case_messages m ON m.case_id = c.case_id
                   WHERE c.status = %s AND (c.status_changed_at, c.case_id) > (%s, %s)
                   GROUP BY c.case_id ORDER BY c.status_changed_at, c.case_id LIMIT %s""",
                (status.value, since, case_id, limit)).fetchall()
        return [QueueEntry(row["case_id"], row["customer_id"], row["order_id"], CaseStatus(row["status"]),
                           tuple(Issue(value) for value in row["issues"]), tuple(row["review_notes"]),
                           _utc(row["status_changed_at"]), _timestamp(row["status_changed_at"]),
                           row["message_count"]) for row in rows]

    def earlier_cases(self, customer_id: str, since: datetime, limit: int,
                      exclude_case_id: str | None = None) -> list[EarlierCase]:
        """The customer's other cases opened since the given time, newest first."""
        with self._connection() as db:
            rows = db.execute(
                "SELECT case_id, order_id, issues, status, created_at FROM cases "
                "WHERE customer_id = %s AND created_at >= %s AND case_id <> %s ORDER BY created_at DESC LIMIT %s",
                (customer_id, since, exclude_case_id or "", limit)).fetchall()
        return [EarlierCase(row["case_id"], row["order_id"], tuple(Issue(value) for value in row["issues"]),
                            CaseStatus(row["status"]), _utc(row["created_at"])) for row in rows]

    # --- refunds -------------------------------------------------------------------

    def refund_case(self, refund_id: str) -> str | None:
        """The case a refund belongs to; it never moves to another case."""
        with self._connection() as db:
            row = db.execute("SELECT case_id FROM refunds WHERE refund_id = %s", (refund_id,)).fetchone()
        return row["case_id"] if row else None

    def approved_refunds(self, order_id: str) -> list[RefundVersion]:
        """The approved versions of every refund of the order, in all cases."""
        with self._connection() as db:
            rows = db.execute(
                "SELECT v.* FROM refunds r JOIN refund_versions v "
                "ON v.refund_id = r.refund_id AND v.version = r.decided_version "
                "WHERE r.order_id = %s AND r.status = 'approved' ORDER BY r.decided_at", (order_id,)).fetchall()
        return [_version(row) for row in rows]

    def operational_state(self, now: datetime) -> dict:
        """Counts and ages for monitoring: cases by status, the longest wait for a support agent,
        payments by status, the oldest payment not yet settled, and stuck jobs by kind."""
        from resolvelane.store.jobs import MAX_ATTEMPTS   # jobs.py builds on this module
        with self.read(), self._connection() as db:
            cases = {row["status"]: row["n"] for row in db.execute(
                "SELECT status, count(*) AS n FROM cases GROUP BY status").fetchall()}
            oldest_review = db.execute("SELECT min(status_changed_at) AS at FROM cases WHERE status = %s",
                                       (CaseStatus.NEEDS_REVIEW.value,)).fetchone()["at"]
            payments = {row["status"]: row["n"] for row in db.execute(
                "SELECT status, count(*) AS n FROM payments GROUP BY status").fetchall()}
            oldest_payment = db.execute(
                "SELECT min(created_at) AS at FROM payments WHERE status IN ('pending', 'unconfirmed')").fetchone()["at"]
            # Jobs past their attempts that are still retried (see store/jobs.py: ``stuck``).
            stuck = {row["kind"]: row["n"] for row in db.execute(
                "SELECT kind, count(*) AS n FROM jobs WHERE state IN ('ready', 'running') AND attempts >= %s "
                "GROUP BY kind", (MAX_ATTEMPTS,)).fetchall()}

        def age(value: datetime | None) -> float:
            return max(0.0, (now - value).total_seconds()) if value else 0.0
        return {"cases": {status.value: cases.get(status.value, 0) for status in CaseStatus},
                "oldest_review_seconds": age(oldest_review),
                "payments": {status.value: payments.get(status.value, 0) for status in PaymentStatus},
                "oldest_pending_payment_seconds": age(oldest_payment), "stuck_jobs": stuck}

    def due_payments(self, now: datetime, limit: int) -> list[tuple[str, str]]:
        """(case ID, payment ID) of payments to attempt or check now, the longest due first."""
        with self._connection() as db:
            rows = db.execute(
                "SELECT case_id, payment_id FROM payments WHERE status IN ('pending', 'unconfirmed') "
                "AND next_attempt_at <= %s ORDER BY next_attempt_at LIMIT %s", (now, limit)).fetchall()
        return [(row["case_id"], row["payment_id"]) for row in rows]

    # --- summaries ---------------------------------------------------------------

    def summary(self, case_id: str) -> CaseSummary | None:
        """The newest summary of the case."""
        with self._connection() as db:
            row = db.execute("SELECT * FROM case_summaries WHERE case_id = %s ORDER BY version DESC LIMIT 1",
                             (case_id,)).fetchone()
        if row is None:
            return None
        return CaseSummary(row["text"], row["covers"], row["version"], _utc(row["created_at"]))

    def save_summary(self, case_id: str, summary: CaseSummary) -> bool:
        """Store a new summary version. False if that version already exists, which means another
        summary was written meanwhile; the caller's summary is based on an older one and is dropped.
        Like every case write, it runs in write(case_key); it raises StoreBusy if the case stays locked."""
        try:
            with (self.write(case_key(case_id)), self._connection(writes=True) as db,
                  db.transaction()):  # a savepoint, so a duplicate leaves an outer unit of work usable
                db.execute("INSERT INTO case_summaries (case_id, version, covers, text, created_at) "
                           "VALUES (%s, %s, %s, %s, %s)",
                           (case_id, summary.version, summary.covers, summary.text, summary.created_at))
        except psycopg.errors.UniqueViolation:
            return False
        return True

    # --- receipts ----------------------------------------------------------------

    def receipt(self, customer_id: str, idempotency_key: str) -> Receipt | None:
        """The customer's receipt for this key, unless it is older than the retention period."""
        with self._connection() as db:
            row = db.execute(
                "SELECT * FROM receipts WHERE customer_id = %s AND idempotency_key = %s AND created_at >= %s",
                (customer_id, idempotency_key, self.clock() - self.RECEIPT_RETENTION)).fetchone()
        if row is None:
            return None
        return Receipt(row["customer_id"], row["idempotency_key"], row["fingerprint"], row["response"],
                       _utc(row["created_at"]))


def _version(row: dict) -> RefundVersion:
    return RefundVersion(row["version"], tuple(RefundLine(**line) for line in row["lines"]),
                         row["delivery_fee_minor"], row["reason"], row["author_role"], row["author_id"],
                         _utc(row["created_at"]))


def _payment(row: dict | None) -> Payment | None:
    if row is None:
        return None
    return Payment(row["payment_id"], row["refund_id"], row["amount_minor"], row["currency"],
                   _utc(row["created_at"]), _utc(row["next_attempt_at"]), PaymentStatus(row["status"]),
                   row["attempts"], row["provider_refund_id"], row["last_error"], _utc(row["completed_at"]))


def _refund(row: dict, versions: list[dict], payment: dict | None = None) -> Refund:
    return Refund(row["refund_id"], row["case_id"], row["order_id"], row["currency"], _utc(row["created_at"]),
                  [_version(version) for version in versions], RefundStatus(row["status"]),
                  row["decided_version"], _utc(row["decided_at"]), row["decided_by"], row["decision_note"],
                  _payment(payment))


def load_case_store(settings: Settings | None = None) -> CaseStore:
    settings = settings or Settings.from_env()
    database = Database.from_settings(settings)
    try:
        store = CaseStore(database)
    except BaseException:
        database.close()
        raise
    store.owns_database = True
    if settings.database_scratch:
        logger.warning("case_store scratch schema=%s; cases are dropped when the process stops", database.schema)
    else:
        logger.info("case_store schema_version=%d", store.schema_version)
    return store
