"""Order events: the contract with the order service, and how one becomes projection and transitions.

By contract (Appendix A10.1) every event on ``order-events`` is a **full snapshot** of one order,
with a producer ``seq`` contiguous per order, the producer's ``source_ts``, and the
``command_id`` it applies, if any. Because each event is a snapshot, a newer one supersedes older
ones; the consumer therefore:

- validates the event against the versioned schema below; a malformed event is poison and goes
  to the DLQ, nothing else does;
- upserts the projection only if ``(projection_version, seq)`` is newer (``OrderStatusStore``);
- derives workflow events from the **stage change** between the stored and the incoming
  snapshot (``picked_up``, ``delivered``, ``cancelled_by_platform``), so a lost event cannot
  lose "delivered" when a later snapshot shows it;
- on a gap (``seq > stored + 1``) for an order with an open workflow, fetches the order from
  the order service before emitting anything;
- enqueues one ``workflow_event`` job per open workflow of the order, in the projection's
  transaction, with an event ID derived from the order, the seq and the stage, so a replay
  claims the same ``workflow_events`` rows and stops.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import logging

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from resolvelane.domain.workflow import event_id_for
from resolvelane.store import CaseStore
from resolvelane.store.cases import order_key
from resolvelane.store.jobs import JobStore
from resolvelane.store.orders import OrderStatusStore
from resolvelane.store.workflows import WorkflowStore

logger = logging.getLogger("resolvelane.events.order_events")

SCHEMA = "order-snapshot/1"
TOPIC = "order-events"
DLQ_TOPIC = "order-events.dlq"
STAGES = ("placed", "accepted", "picked_up", "delivered")
# Stage crossings that workflows react to, in the order they happen.
CROSSINGS = (("picked_up", "picked_up"), ("delivered", "delivered"))
# What the columns can hold: seq is a bigint, quantities are integers. Amounts stay far below
# either; a larger number is a producer bug, refused here rather than failing at the database.
MAX_SEQ = 2**63 - 1
MAX_INT = 2**31 - 1
MAX_MINOR = 10**12


class _Part(BaseModel):
    """Postgres text cannot hold U+0000, so a string carrying it makes the event malformed."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    @field_validator("*")
    @classmethod
    def _no_nul(cls, value):
        if isinstance(value, str) and "\x00" in value:
            raise ValueError("text must not contain U+0000")
        return value


class SnapshotItem(_Part):
    item_id: str = Field(min_length=1, max_length=200)
    name: str = Field(min_length=1, max_length=500)
    quantity: int = Field(gt=0, le=MAX_INT, strict=True)
    unit_price_minor: int = Field(ge=0, le=MAX_MINOR, strict=True)


class TimelineEntry(_Part):
    stage: Literal["placed", "accepted", "picked_up", "delivered", "cancelled"]
    at: AwareDatetime


class Payment(_Part):
    state: Literal["authorized", "captured", "voided", "refunded"]
    amount_minor: int = Field(ge=0, le=MAX_MINOR, strict=True)


class PackingShortage(_Part):
    item_id: str = Field(min_length=1, max_length=200)
    short_qty: int = Field(gt=0, le=MAX_INT, strict=True)


class OrderSnapshot(_Part):
    """Version 1 of the order-service contract (owned by the orders team)."""
    schema_: Literal["order-snapshot/1"] = Field(alias="schema")
    order_id: str = Field(min_length=1, max_length=200)
    seq: int = Field(ge=1, le=MAX_SEQ, strict=True)
    source_ts: AwareDatetime
    stage: Literal["placed", "accepted", "picked_up", "delivered", "cancelled"]
    customer_id: str = Field(min_length=1, max_length=200)
    merchant_id: str = Field(min_length=1, max_length=200)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    items: tuple[SnapshotItem, ...] = Field(min_length=1, max_length=200)
    total_minor: int = Field(ge=0, le=MAX_MINOR, strict=True)
    estimated_delivery_at: AwareDatetime
    timeline: tuple[TimelineEntry, ...] = Field(min_length=1, max_length=50)
    payment: Payment
    packing_exceptions: tuple[PackingShortage, ...] = Field(default=(), max_length=200)
    command_id: str | None = Field(default=None, max_length=200)
    cancelled_by: Literal["customer", "platform", "merchant"] | None = None

    def to_json(self) -> dict:
        return json.loads(self.model_dump_json(by_alias=True))


class MalformedEvent(ValueError):
    """Poison: the event does not match the schema. It goes to the DLQ; nothing else does."""


def parse_snapshot(raw: bytes | str | dict) -> OrderSnapshot:
    try:
        data = json.loads(raw) if isinstance(raw, (bytes, str)) else raw
        return OrderSnapshot.model_validate(data)
    except Exception as error:
        # Any failure to read the bytes as a snapshot is the event's fault, not ours: ValueError and
        # ValidationError, but also RecursionError from deeply nested JSON. It goes to the DLQ.
        raise MalformedEvent(f"{type(error).__name__}: {str(error)[:300]}") from None


def crossings(before: str | None, after: str, cancelled_by: str | None = None) -> list[str]:
    """Workflow events for a stage change from ``before`` (None: first seen) to ``after``."""
    if after == "cancelled":
        if before == "cancelled":
            return []
        return ["cancelled_by_platform"] if cancelled_by in ("platform", "merchant") else []
    if before == "cancelled" or after not in STAGES:
        return []
    start = STAGES.index(before) if before in STAGES else -1
    reached = STAGES.index(after)
    return [event for stage, event in CROSSINGS if start < STAGES.index(stage) <= reached]


@dataclass
class Applied:
    order_id: str
    seq: int
    outcome: str                       # "projected", "stale", "gap_fetched"
    events: list[str] = field(default_factory=list)
    jobs: int = 0


Fetch = Callable[[str], dict | None]  # GET /orders/{id} at the order service: a snapshot, or None


class Projector:
    """Applies one validated snapshot: projection, packing exceptions, transitions, jobs."""

    def __init__(self, cases: CaseStore, projection_version: int = 1, fetch: Fetch | None = None):
        self.cases = cases
        self.projection_version = projection_version
        self.fetch = fetch
        self.orders = OrderStatusStore(cases)
        self.workflows = WorkflowStore(cases)
        self.jobs = JobStore(cases)

    def apply(self, snapshot: OrderSnapshot) -> Applied:
        order_id = snapshot.order_id
        stored = self.orders.get(order_id)
        open_workflows = self.workflows.open_workflows_for_order(order_id)
        outcome = "projected"
        gap = stored is not None and snapshot.seq > stored.seq + 1 and stored.projection_version == self.projection_version
        if gap and open_workflows and self.fetch is not None:
            # Outside any transaction: the order service may be slow. The fetched snapshot is at
            # least as new as the event, so transitions come from it.
            current = self._fetch(order_id)
            if current is not None and current.seq >= snapshot.seq:
                snapshot, outcome = current, "gap_fetched"
        with self.cases.write(order_key(order_id)):
            result = self.orders.project(
                order_id=order_id, projection_version=self.projection_version, seq=snapshot.seq, stage=snapshot.stage,
                customer_id=snapshot.customer_id, snapshot=snapshot.to_json(), source_ts=snapshot.source_ts,
                gap_after_seq=stored.seq if gap and outcome != "gap_fetched" else None)
            if not result.applied:
                return Applied(order_id, snapshot.seq, "stale")
            for shortage in snapshot.packing_exceptions:
                self.workflows.record_packing_exception(order_id, shortage.item_id, shortage.short_qty)
            before = result.before.stage if result.before is not None else None
            events = crossings(before, snapshot.stage, snapshot.cancelled_by)
            jobs = 0
            for key in self.workflows.open_workflows_for_order(order_id):
                for event in events:
                    event_id = event_id_for("order", order_id, event)
                    jobs += self.jobs.enqueue("workflow_event", {
                        "case_id": key.case_id, "reason": key.reason, "instance": key.instance, "kind": event,
                        "source": "order_event", "event_id": str(event_id),
                        "payload": {"order_id": order_id, "seq": snapshot.seq, "stage": snapshot.stage,
                                    "payment": snapshot.payment.model_dump()}},
                        dedup_key=f"order_event:{key}:{event_id}")
        return Applied(order_id, snapshot.seq, outcome, events, jobs)

    def _fetch(self, order_id: str) -> OrderSnapshot | None:
        """The order service's current snapshot, or None if it could not be had. A failed fetch
        never holds up or dead-letters the healthy event: it is projected with the gap marked."""
        try:
            fetched = self.fetch(order_id)
            return parse_snapshot(fetched) if fetched is not None else None
        except MalformedEvent as error:
            logger.warning("gap_fetch_malformed order=%s error=%s", order_id, str(error)[:200])
        except Exception as error:  # the order service is down or slow: the gap stays marked
            logger.warning("gap_fetch_failed order=%s error=%s", order_id, type(error).__name__)
        return None

