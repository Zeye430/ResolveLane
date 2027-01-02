"""Workflows, events, forms and signals: the records the orchestrator reads and writes."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime

# A stable namespace, so the same source event always gets the same event ID (a replayed order
# event or a retried job claims the same workflow_events row and stops there).
EVENT_NAMESPACE = uuid.UUID("6f0c2b1e-58a1-4a39-9e3c-2f3b9d7a1c11")


def event_id_for(*parts: object) -> uuid.UUID:
    return uuid.uuid5(EVENT_NAMESPACE, "\x1f".join(str(part) for part in parts))


@dataclass(frozen=True)
class WorkflowKey:
    case_id: str
    reason: str
    instance: int

    def __str__(self) -> str:
        return f"{self.case_id}/{self.reason}/{self.instance}"


@dataclass(frozen=True)
class Workflow:
    case_id: str
    reason: str
    instance: int
    state: str
    version: int
    release: str
    terminal: bool
    order_id: str | None
    context: dict
    created_at: datetime
    updated_at: datetime
    follows_instance: int | None = None
    timer_at: datetime | None = None
    timer_event: str | None = None
    timer_action: str | None = None
    timer_version: int = 0
    sla_breached_at: datetime | None = None

    @property
    def key(self) -> WorkflowKey:
        return WorkflowKey(self.case_id, self.reason, self.instance)

    def with_(self, **changes) -> "Workflow":
        return replace(self, **changes)


@dataclass(frozen=True)
class Event:
    """One event for one workflow. ``payload`` is a record written by code (a form, a command
    result, an order snapshot's stage), never text from the model."""
    kind: str
    source: str
    event_id: uuid.UUID = field(default_factory=uuid.uuid4)
    payload: dict = field(default_factory=dict)
    actor: str = "system"


@dataclass(frozen=True)
class Transitioned:
    """What applying an event did to one workflow."""
    key: WorkflowKey
    event: str
    outcome: str  # "moved", "duplicate", "ignored", "terminal", "stale_timer", "missing"
    from_state: str | None = None
    to_state: str | None = None
    effect: str | None = None


@dataclass(frozen=True)
class ClaimForm:
    form_id: uuid.UUID
    case_id: str
    reason: str
    instance: int
    order_id: str
    kind: str
    items: tuple[tuple[str, int], ...]   # (item_id, quantity)
    submitted_at: datetime
    eligible_until: datetime
    auto_eligible: bool
    delivered_at: datetime | None = None
    photo_key: str | None = None
    details: dict = field(default_factory=dict)


@dataclass(frozen=True)
class InputSignal:
    case_id: str
    input_seq: int
    safety_kw: bool
    human_kw: bool
    reason: str | None = None
    top_reasons: tuple[str, ...] = ()
    safety_score: float | None = None
    screened_at: datetime | None = None


@dataclass(frozen=True)
class PackingException:
    packing_exception_id: uuid.UUID
    version: int
    order_id: str
    item_id: str
    short_qty: int
    consumed_qty: int

    @property
    def open_qty(self) -> int:
        return self.short_qty - self.consumed_qty


@dataclass(frozen=True)
class OrderStatusRow:
    """The projection of one order: the newest snapshot, and when the producer took it."""
    order_id: str
    projection_version: int
    seq: int
    stage: str
    customer_id: str
    snapshot: dict
    source_ts: datetime
    updated_at: datetime
    gap_at: datetime | None = None
    gap_after_seq: int | None = None


@dataclass(frozen=True)
class Job:
    job_id: uuid.UUID
    kind: str
    payload: dict
    attempts: int
    lease_token: uuid.UUID
    ready_at: datetime
