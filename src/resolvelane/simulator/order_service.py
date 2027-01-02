"""order-sim: the order service's side of support's contracts, simulated (DESIGN §3.7, A1.2, A11).

    uvicorn --factory resolvelane.simulator.order_service:serve --port 8000

It owns the orders. Every change to an order increments the order's ``seq`` and publishes the
full snapshot to Kafka ``order-events``, keyed by order ID (the contract of Appendix A10.1).
Support reads:

- ``GET /orders/{id}/snapshot``: the current snapshot, for the consumer's gap fetch;
- ``POST /orders/{id}/cancel``: the conditional cancel ("only if still ``placed``"), with the
  command ID as the idempotency key: ``cancelled``, ``not_cancelled`` or ``pending``; a pending
  cancel is decided later and read with ``GET /orders/{id}/commands/{command_id}``;
- ``PATCH /orders/{id}``: an address, instructions or courier-note change (P2 adds quotes for
  item changes);
- v1's ``GET /orders/{id}`` and ``GET /customers/{id}/orders``, which the API still reads.

``/sim/...`` endpoints drive the simulation for tests and the demo: create an order, move it to a
stage, make the merchant slow to decide a cancel, publish a record as it is (including a
malformed one).
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from resolvelane.schemas import CustomerOrderView
from resolvelane.simulator.fixtures import ORDERS
from resolvelane.simulator.order_source import InMemoryOrderSource

logger = logging.getLogger("resolvelane.order_sim")

STAGES = ("placed", "accepted", "picked_up", "delivered")
_V1_STAGE = {"order_placed": "placed", "merchant_accepted": "accepted", "picked_up": "picked_up",
             "delivered": "delivered", "cancelled": "cancelled"}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def v1_snapshot(order) -> dict:
    """A v1 fixture order as a version-1 snapshot (its history is its timeline)."""
    timeline = [{"stage": _V1_STAGE[event.event_type.value], "at": event.occurred_at.isoformat()}
                for event in order.delivery_events if event.event_type.value in _V1_STAGE]
    stage = timeline[-1]["stage"]
    return {"schema": "order-snapshot/1", "order_id": order.order_id, "seq": 1,
            "source_ts": order.delivery_events[-1].occurred_at.isoformat(), "stage": stage,
            "customer_id": order.customer_id, "merchant_id": order.merchant_id, "currency": order.currency,
            "items": [item.model_dump() for item in order.items], "total_minor": order.total_minor,
            "estimated_delivery_at": order.estimated_delivery_at.isoformat(), "timeline": timeline,
            "payment": {"state": "refunded" if stage == "cancelled" else "captured", "amount_minor": order.total_minor},
            "packing_exceptions": [], "command_id": None,
            "cancelled_by": "merchant" if stage == "cancelled" else None}


def demo_snapshots(now: datetime) -> list[dict]:
    """Invented P1 demo orders, timed from ``now`` (the simulator's start)."""
    def at(minutes: float) -> str:
        return (now + timedelta(minutes=minutes)).isoformat()

    burger_meal = [{"item_id": "burger", "name": "Burger", "quantity": 1, "unit_price_minor": 650},
                   {"item_id": "fries", "name": "Fries", "quantity": 1, "unit_price_minor": 350}]
    base = {"schema": "order-snapshot/1", "seq": 1, "customer_id": "demo-customer-102",
            "merchant_id": "demo-merchant-203", "currency": "USD", "command_id": None, "cancelled_by": None}
    return [
        # The missing-items fixture (DESIGN §4.2): delivered 40 minutes ago, the packing system
        # recorded the burger as short.
        {**base, "order_id": "demo-order-2204", "source_ts": at(-40), "stage": "delivered", "items": burger_meal,
         "total_minor": 1000, "estimated_delivery_at": at(-45),
         "timeline": [{"stage": "placed", "at": at(-80)}, {"stage": "accepted", "at": at(-75)},
                      {"stage": "picked_up", "at": at(-55)}, {"stage": "delivered", "at": at(-40)}],
         "payment": {"state": "captured", "amount_minor": 1000},
         "packing_exceptions": [{"item_id": "burger", "short_qty": 1}]},
        # Placed a minute ago, the hold not captured: a cancel is a void (rule 0).
        {**base, "order_id": "demo-order-2205", "source_ts": at(-1), "stage": "placed",
         "items": [{"item_id": "curry", "name": "Green curry", "quantity": 5, "unit_price_minor": 1500}],
         "total_minor": 7500, "estimated_delivery_at": at(40), "timeline": [{"stage": "placed", "at": at(-1)}],
         "payment": {"state": "authorized", "amount_minor": 7500}, "packing_exceptions": []},
    ]


class OrderSim:
    """The orders, their seq, and the commands support sent. Thread-safe; state is in memory."""

    def __init__(self, snapshots: list[dict], publish: Callable[[str, bytes], None] | None = None,
                 clock: Callable[[], datetime] = _utc_now, seq_base: int = 0):
        self.clock = clock
        self.publish_raw = publish
        self._lock = threading.Lock()
        self.orders: dict[str, dict] = {}
        self.commands: dict[str, dict] = {}            # command_id -> {order_id, operation, result, ...}
        self.cancel_decision_after: dict[str, timedelta] = {}  # order -> how long the merchant takes
        self.changes: list[dict] = []                  # applied address, instructions and courier-note changes
        for snapshot in snapshots:
            self.orders[snapshot["order_id"]] = {**snapshot, "seq": snapshot["seq"] + seq_base}

    # --- reads ---------------------------------------------------------------------------------

    def snapshot(self, order_id: str) -> dict | None:
        with self._lock:
            order = self.orders.get(order_id)
            return json.loads(json.dumps(order)) if order else None

    # --- changes (each publishes the new snapshot) ----------------------------------------------

    def _bump(self, order: dict, **changes) -> dict:
        order.update(changes)
        order["seq"] += 1
        order["source_ts"] = self.clock().isoformat()
        return json.loads(json.dumps(order))

    def _emit(self, snapshot: dict) -> None:
        if self.publish_raw is not None:
            self.publish_raw(snapshot["order_id"], json.dumps(snapshot).encode())

    def put(self, snapshot: dict, publish: bool = True) -> dict:
        with self._lock:
            self.orders[snapshot["order_id"]] = dict(snapshot)
            copy = json.loads(json.dumps(snapshot))
        if publish:
            self._emit(copy)
        return copy

    def advance(self, order_id: str, stage: str, cancelled_by: str | None = None, publish: bool = True) -> dict:
        with self._lock:
            order = self.orders[order_id]
            timeline = order["timeline"] + [{"stage": stage, "at": self.clock().isoformat()}]
            changes = {"stage": stage, "timeline": timeline}
            if stage == "cancelled":
                changes["cancelled_by"] = cancelled_by or "merchant"
            if stage == "picked_up" and order["payment"]["state"] == "authorized":
                changes["payment"] = {**order["payment"], "state": "captured"}
            snapshot = self._bump(order, **changes)
        if publish:
            self._emit(snapshot)
        return snapshot

    def publish_all(self) -> int:
        with self._lock:
            snapshots = [json.loads(json.dumps(order)) for order in self.orders.values()]
        for snapshot in snapshots:
            self._emit(snapshot)
        return len(snapshots)

    # --- the conditional cancel (A1.2) -----------------------------------------------------------

    def cancel(self, order_id: str, command_id: str, stage_in: list[str]) -> tuple[int, dict]:
        with self._lock:
            if command_id in self.commands:
                return self._answer(command_id)
            if order_id not in self.orders:
                raise KeyError(order_id)
            delay = self.cancel_decision_after.get(order_id)
            self.commands[command_id] = {"order_id": order_id, "operation": "cancel", "stage_in": stage_in,
                                         "asked_at": self.clock(), "decide_at": self.clock() + (delay or timedelta()),
                                         "result": None}
        self.decide_due()
        with self._lock:
            return self._answer(command_id)

    def command(self, order_id: str, command_id: str) -> tuple[int, dict]:
        self.decide_due()
        with self._lock:
            command = self.commands.get(command_id)
            if command is None or command["order_id"] != order_id:
                raise KeyError(command_id)
            return self._answer(command_id)

    def decide_due(self) -> None:
        """The merchant decides pending cancels whose time has come."""
        published = []
        with self._lock:
            now = self.clock()
            for command_id, command in self.commands.items():
                if command["operation"] != "cancel" or command["result"] is not None or command["decide_at"] > now:
                    continue
                order = self.orders[command["order_id"]]
                if order["stage"] in command["stage_in"]:
                    snapshot = self._bump(order, stage="cancelled", cancelled_by="customer", command_id=command_id,
                                          timeline=order["timeline"] + [{"stage": "cancelled", "at": now.isoformat()}])
                    command["result"] = {"result": "cancelled", "stage_at_cancel": command["stage_in"][0],
                                         "payment": dict(order["payment"])}
                    published.append(snapshot)
                else:
                    command["result"] = {"result": "not_cancelled", "stage": order["stage"],
                                         "payment": dict(order["payment"])}
        for snapshot in published:
            self._emit(snapshot)

    def _answer(self, command_id: str) -> tuple[int, dict]:
        result = self.commands[command_id]["result"]
        if result is None:
            return 202, {"result": "pending", "command_id": command_id}
        return (200 if result["result"] == "cancelled" else 409), {**result, "command_id": command_id}

    # --- changes before pickup (A11) ------------------------------------------------------------

    def change(self, order_id: str, command_id: str, change: dict, expected_stage: str | None) -> tuple[int, dict]:
        with self._lock:
            if command_id in self.commands:
                stored = self.commands[command_id]["result"]
                return (200 if stored["result"] != "refused" else 409), stored
            order = self.orders[order_id]
            kind = change.get("kind")
            stage = order["stage"]
            allowed = {"address": ("placed", "accepted"), "instructions": ("placed", "accepted"),
                       "courier_note": ("placed", "accepted", "picked_up")}
            if kind not in allowed or stage not in allowed[kind] or (expected_stage and expected_stage != stage):
                result = {"result": "refused", "stage": stage}
                self.commands[command_id] = {"order_id": order_id, "operation": "change", "result": result}
                return 409, result
            self.changes.append({"order_id": order_id, "kind": kind, "value": change.get("value"),
                                 "command_id": command_id})
            snapshot = self._bump(order, command_id=command_id)
            result = {"result": "note_added" if kind == "courier_note" else "applied", "stage": stage}
            self.commands[command_id] = {"order_id": order_id, "operation": "change", "result": result}
        self._emit(snapshot)
        return 200, result


class CancelBody(BaseModel):
    condition: dict = {"stage_in": ["placed"]}
    requested_by: str = ""
    request_ref: str = ""


class ChangeBody(BaseModel):
    change: dict
    expected_stage: str | None = None


class AdvanceBody(BaseModel):
    stage: str
    cancelled_by: str | None = None
    publish: bool = True


class SlowCancelBody(BaseModel):
    decide_after_s: float


def seq_base(started: datetime) -> int:
    """Where a simulator started at ``started`` begins its seqs: its start in milliseconds, so a
    restarted simulator's events are newer than the last run's (which advanced far fewer times
    than a millisecond each), and the projection does not take them for stale ones."""
    return int(started.timestamp() * 1000)


class PublishFailed(Exception):
    """Kafka did not confirm the snapshot."""


def kafka_publisher(bootstrap: str, topic: str, producer=None) -> Callable[[str, bytes], None]:
    if producer is None:
        from resolvelane.events.consumer import make_producer

        producer = make_producer(bootstrap)

    def publish(key: str, value: bytes) -> None:
        errors = []
        producer.produce(topic, key=key.encode(), value=value,
                         on_delivery=lambda error, _message: errors.append(error) if error else None)
        if producer.flush(10) or errors:
            raise PublishFailed(f"snapshot of {key} not confirmed: {errors[0] if errors else 'flush timed out'}")
    return publish


def create_service(sim: OrderSim | None = None) -> FastAPI:
    orders = InMemoryOrderSource(ORDERS)
    if sim is None:
        sim = OrderSim([v1_snapshot(order) for order in ORDERS] + demo_snapshots(_utc_now()))
    service = FastAPI(title="order-sim")
    service.state.sim = sim

    @service.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    # v1's reads, which the API's order lookup still uses.
    @service.get("/orders/{order_id}", response_model=CustomerOrderView)
    def get_order(order_id: str) -> CustomerOrderView:
        order = orders.get(order_id)
        if order is None:
            raise HTTPException(404, "no such order")
        return CustomerOrderView.model_validate(order)

    @service.get("/customers/{customer_id}/orders", response_model=list[CustomerOrderView])
    def customer_orders(customer_id: str) -> list[CustomerOrderView]:
        return [CustomerOrderView.model_validate(order) for order in orders.for_customer(customer_id)]

    # The snapshot contract.
    @service.get("/orders/{order_id}/snapshot")
    def get_snapshot(order_id: str) -> dict:
        snapshot = sim.snapshot(order_id)
        if snapshot is None:
            raise HTTPException(404, "no such order")
        return snapshot

    @service.post("/orders/{order_id}/cancel")
    def cancel(order_id: str, body: CancelBody, idempotency_key: str = Header(alias="Idempotency-Key")):
        try:
            status, answer = sim.cancel(order_id, idempotency_key, list(body.condition.get("stage_in", ["placed"])))
        except KeyError:
            raise HTTPException(404, "no such order") from None
        return JSONResponse(answer, status_code=status)

    @service.get("/orders/{order_id}/commands/{command_id}")
    def command(order_id: str, command_id: str):
        try:
            status, answer = sim.command(order_id, command_id)
        except KeyError:
            raise HTTPException(404, "no such command") from None
        return JSONResponse(answer, status_code=status)

    @service.patch("/orders/{order_id}")
    def change(order_id: str, body: ChangeBody, idempotency_key: str = Header(alias="Idempotency-Key")):
        if sim.snapshot(order_id) is None:
            raise HTTPException(404, "no such order")
        status, answer = sim.change(order_id, idempotency_key, body.change, body.expected_stage)
        return JSONResponse(answer, status_code=status)

    # Driving the simulation.
    @service.post("/sim/orders")
    async def put_order(request: Request) -> dict:
        return sim.put(await request.json())

    @service.post("/sim/orders/{order_id}/advance")
    def advance(order_id: str, body: AdvanceBody) -> dict:
        if sim.snapshot(order_id) is None:
            raise HTTPException(404, "no such order")
        return sim.advance(order_id, body.stage, body.cancelled_by, body.publish)

    @service.post("/sim/orders/{order_id}/slow-cancel")
    def slow_cancel(order_id: str, body: SlowCancelBody) -> dict:
        sim.cancel_decision_after[order_id] = timedelta(seconds=body.decide_after_s)
        return {"order_id": order_id, "decide_after_s": body.decide_after_s}

    @service.post("/sim/publish-all")
    def publish_all() -> dict:
        return {"published": sim.publish_all()}

    @service.post("/sim/publish-raw/{order_id}")
    async def publish_raw(order_id: str, request: Request) -> dict:
        if sim.publish_raw is None:
            raise HTTPException(409, "no Kafka producer configured")
        sim.publish_raw(order_id, await request.body())
        return {"published": True}

    return service


class HttpOrderService:
    """Support's client of the order service: snapshot reads and order commands."""

    def __init__(self, base_url: str = "http://order-sim", timeout_s: float = 5.0, client: httpx.Client | None = None):
        self.client = client or httpx.Client(base_url=base_url, timeout=timeout_s)

    def snapshot(self, order_id: str) -> dict | None:
        response = self.client.get(f"/orders/{order_id}/snapshot")
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json()

    def cancel(self, order_id: str, command_id: str, requested_by: str, request_ref: str) -> dict:
        response = self.client.post(f"/orders/{order_id}/cancel", headers={"Idempotency-Key": command_id},
                                    json={"condition": {"stage_in": ["placed"]}, "requested_by": requested_by,
                                          "request_ref": request_ref})
        if response.status_code not in (200, 202, 409):
            response.raise_for_status()
        return response.json()

    def command(self, order_id: str, command_id: str) -> dict | None:
        """The command's answer, or None if the order service has no such command."""
        response = self.client.get(f"/orders/{order_id}/commands/{command_id}")
        if response.status_code == 404:
            return None
        if response.status_code not in (200, 202, 409):
            response.raise_for_status()
        return response.json()

    def change(self, order_id: str, command_id: str, change: dict, expected_stage: str | None = None) -> dict:
        response = self.client.patch(f"/orders/{order_id}", headers={"Idempotency-Key": command_id},
                                     json={"change": change, "expected_stage": expected_stage})
        if response.status_code not in (200, 409):
            response.raise_for_status()
        return response.json()


def serve() -> FastAPI:
    """The service with this process's logging set up, for uvicorn --factory. A factory rather than
    a module-level app, so importing this module (the worker does, for the client) changes nothing.
    With Kafka configured it publishes every order's snapshot at start, so a fresh projection fills."""
    from resolvelane.logs import configure_logging
    from resolvelane.settings import Settings

    settings = Settings.from_env(service="order-sim")
    configure_logging(settings)
    publish = None
    if settings.order_sim_publishes:
        from resolvelane.events.order_events import TOPIC
        publish = kafka_publisher(settings.kafka_bootstrap_servers, TOPIC)
    started = _utc_now()
    sim = OrderSim([v1_snapshot(order) for order in ORDERS] + demo_snapshots(started), publish,
                   seq_base=seq_base(started))
    if publish is not None:
        logger.info("order_sim_published orders=%d", sim.publish_all())
    return create_service(sim)
