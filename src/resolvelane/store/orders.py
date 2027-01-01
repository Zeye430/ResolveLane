"""The order-status projection, written by the Kafka consumer (Appendix A10.1).

One write rule: an incoming snapshot replaces the stored row only if its
``(projection_version, seq)`` is newer. An older or replayed event changes nothing, and cannot
make a row look fresh, because freshness is the producer's ``source_ts``, never our write time.
The write holds the order's advisory lock, so a live consumer and a rebuild serialize per order,
and the caller decides transitions from the row it replaced.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from psycopg.types.json import Jsonb

from resolvelane.domain.workflow import OrderStatusRow
from resolvelane.store.cases import CaseStore, order_key
from resolvelane.store.workflows import order_status_row


@dataclass(frozen=True)
class Projected:
    before: OrderStatusRow | None   # the stored row, as it was
    after: OrderStatusRow | None    # the stored row now
    applied: bool                   # the snapshot was newer and replaced it


class OrderStatusStore:
    def __init__(self, cases: CaseStore):
        self.cases = cases

    def project(self, *, order_id: str, projection_version: int, seq: int, stage: str, customer_id: str,
                snapshot: dict, source_ts: datetime, gap_after_seq: int | None = None) -> Projected:
        """Inside write(order_key(order_id)), or in a unit of its own."""
        now = self.cases.clock()
        with self.cases.write(order_key(order_id)), self.cases._connection(writes=True) as db:
            before = db.execute("SELECT * FROM order_status WHERE order_id = %s FOR UPDATE", (order_id,)).fetchone()
            row = db.execute(
                """INSERT INTO order_status AS current (order_id, projection_version, seq, stage, customer_id, snapshot,
                       source_ts, updated_at, gap_at, gap_after_seq)
                   VALUES (%(order_id)s, %(version)s, %(seq)s, %(stage)s, %(customer)s, %(snapshot)s, %(source_ts)s,
                       %(now)s, %(gap_at)s, %(gap_after)s)
                   ON CONFLICT (order_id) DO UPDATE SET projection_version = excluded.projection_version,
                       seq = excluded.seq, stage = excluded.stage, customer_id = excluded.customer_id,
                       snapshot = excluded.snapshot, source_ts = excluded.source_ts, updated_at = excluded.updated_at,
                       gap_at = excluded.gap_at, gap_after_seq = excluded.gap_after_seq
                   WHERE (excluded.projection_version, excluded.seq) > (current.projection_version, current.seq)
                   RETURNING *""",
                {"order_id": order_id, "version": projection_version, "seq": seq, "stage": stage,
                 "customer": customer_id, "snapshot": Jsonb(snapshot), "source_ts": source_ts, "now": now,
                 "gap_at": now if gap_after_seq is not None else None, "gap_after": gap_after_seq}).fetchone()
            after = row or before
        return Projected(order_status_row(before) if before else None, order_status_row(after) if after else None,
                         row is not None)

    def get(self, order_id: str) -> OrderStatusRow | None:
        with self.cases._connection() as db:
            row = db.execute("SELECT * FROM order_status WHERE order_id = %s", (order_id,)).fetchone()
        return order_status_row(row) if row else None

    def for_customer(self, customer_id: str) -> list[OrderStatusRow]:
        with self.cases._connection() as db:
            rows = db.execute("SELECT * FROM order_status WHERE customer_id = %s ORDER BY source_ts DESC",
                              (customer_id,)).fetchall()
        return [order_status_row(row) for row in rows]

    def versions(self) -> dict[int, int]:
        """How many rows each projection version holds (a rebuild is done when the old one is gone)."""
        with self.cases._connection() as db:
            return {row["projection_version"]: row["n"] for row in db.execute(
                "SELECT projection_version, count(*) AS n FROM order_status GROUP BY projection_version").fetchall()}
