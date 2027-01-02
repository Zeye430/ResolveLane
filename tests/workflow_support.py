"""Shared test helpers for the P1 workflow tests: a settable clock, cases, order snapshots."""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone

from resolvelane.domain.case import CaseMessage, MessageRole
from resolvelane.orchestrator.engine import Orchestrator
from resolvelane.orchestrator.ports import Ports, RemedyRequest
from resolvelane.store import CaseStore
from resolvelane.store.cases import case_key
from resolvelane.events.order_events import Projector, parse_snapshot

T0 = datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc)
STAGES = ("placed", "accepted", "picked_up", "delivered")


class Clock:
    def __init__(self, now: datetime = T0):
        self.now = now
        self._lock = threading.Lock()

    def __call__(self) -> datetime:
        with self._lock:
            return self.now

    def advance(self, **delta) -> datetime:
        with self._lock:
            self.now += timedelta(**delta)
            return self.now


class RecordingRemedies:
    """A RemedyPort that only records what P2 would be asked to do."""

    def __init__(self):
        self.requests: list[RemedyRequest] = []

    def issue(self, request: RemedyRequest) -> None:
        self.requests.append(request)


def orchestrator(store: CaseStore, remedies=None, **kwargs) -> Orchestrator:
    return Orchestrator(store, Ports(remedies if remedies is not None else RecordingRemedies()), **kwargs)


def new_case(store: CaseStore, customer_id: str = "demo-customer-102") -> str:
    case = store.new_case(customer_id)
    case.messages.append(CaseMessage(MessageRole.CUSTOMER, "hello", store.clock()))
    store.commit(case)
    return case.case_id


def open_workflow(orch: Orchestrator, case_id: str, reason: str, **kwargs):
    with orch.cases.write(case_key(case_id)):
        workflow, _ = orch.open(case_id, reason, **kwargs)
    return workflow


def snapshot(order_id: str = "demo-order-2204", *, seq: int = 1, stage: str = "delivered",
             customer_id: str = "demo-customer-102", source_ts: datetime | None = None,
             eta: datetime | None = None, payment_state: str = "captured", packing_exceptions=(),
             items=None, timeline=None, at: datetime | None = None) -> dict:
    """A snapshot taken at ``at`` (default T0): placed 80 minutes earlier, delivered 40 minutes ago."""
    at = at or T0
    source_ts = source_ts or at - timedelta(minutes=1)
    eta = eta or at - timedelta(minutes=50)
    items = items or [{"item_id": "burger", "name": "Burger", "quantity": 1, "unit_price_minor": 650},
                      {"item_id": "fries", "name": "Fries", "quantity": 1, "unit_price_minor": 350}]
    total = sum(item["unit_price_minor"] * item["quantity"] for item in items)
    if timeline is None:
        placed = at - timedelta(minutes=80)
        offsets = {"placed": 0, "accepted": 5, "picked_up": 25, "delivered": 40, "cancelled": 3}
        stages = ["placed", "cancelled"] if stage == "cancelled" else list(STAGES[:STAGES.index(stage) + 1])
        timeline = [{"stage": name, "at": (placed + timedelta(minutes=offsets[name])).isoformat()} for name in stages]
    return {"schema": "order-snapshot/1", "order_id": order_id, "seq": seq, "source_ts": source_ts.isoformat(),
            "stage": stage, "customer_id": customer_id, "merchant_id": "demo-merchant-201", "currency": "USD",
            "items": items, "total_minor": total, "estimated_delivery_at": eta.isoformat(), "timeline": timeline,
            "payment": {"state": payment_state, "amount_minor": total},
            "packing_exceptions": [{"item_id": item_id, "short_qty": qty} for item_id, qty in packing_exceptions],
            "command_id": None}


def project(store: CaseStore, data: dict, projection_version: int = 1, fetch=None):
    """The consumer's work for one event, without Kafka."""
    return Projector(store, projection_version, fetch).apply(parse_snapshot(data))
