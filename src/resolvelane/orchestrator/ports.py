"""Where the orchestrator stops and later phases take over.

The orchestrator decides *that* something happens; these ports carry it out. Each is called
inside the transition's transaction and may only write records there (a job, a row); any I/O to
another service runs later, in a worker, and its outcome comes back as an event
(``effect_confirmed``, ``effect_refused``, ``cancel_cancelled``, ...).

In P1 the money and approval ports are **stubs**, marked as such:

- ``RemedyPort``: P2 builds remedies, the reservation ledger, payment and wallet commands with
  lease fencing and reconciliation behind it. The P1 stub enqueues a ``remedy_effect`` job; the
  worker sends it to the wallet stub (credits) or the payment stub (refunds, voids), and the
  answer becomes ``effect_confirmed`` or ``effect_refused``.
- ``ApprovalPort`` and ``HandoffPort``: P3 builds the precedence table, the approval desk, claims
  and the priority queue. The P1 stubs record the request on the workflow and log it; they do
  not silence the AI (P3's ``owner = queue`` does).
- ``Pager``: P7 sends pages to the local alert receiver; P1 logs them and records them once.

Order commands (cancel, change) go to order-sim through the same job route in P1; P2 adds the
``order_commands`` table with its constraints and reconciliation by command ID.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Protocol

from resolvelane.domain.workflow import WorkflowKey

logger = logging.getLogger("resolvelane.orchestrator")


@dataclass(frozen=True)
class RemedyRequest:
    """What P2 turns into a remedy row and a command. ``decided_by`` is ``system:auto`` for an
    automatic decision (rule 0 or rule 4) and the approver otherwise."""
    request_id: str          # stable per workflow transition: the P2 command ID derives from it
    case_id: str
    reason: str
    instance: int
    order_id: str
    customer_id: str
    rung: str                # credit, partial_refund, full_refund, void
    amount_minor: int
    currency: str
    decided_by: str
    tier: str                # AUTO, SINGLE (P3 computes the real tier)
    evidence: dict = field(default_factory=dict)
    items: tuple[tuple[str, int, int], ...] = ()  # (item_id, qty, value_minor)

    def to_json(self) -> dict:
        data = asdict(self)
        data["items"] = [list(item) for item in self.items]
        return data

    @classmethod
    def from_json(cls, data: dict) -> "RemedyRequest":
        return cls(**{**data, "items": tuple(tuple(item) for item in data.get("items", ()))})


class RemedyPort(Protocol):
    def issue(self, request: RemedyRequest) -> None: ...


class ApprovalPort(Protocol):
    def queue(self, key: WorkflowKey, proposal: dict) -> None: ...


class HandoffPort(Protocol):
    def hand_off(self, key: WorkflowKey, priority: str, note: str) -> None: ...


class Pager(Protocol):
    def page(self, team: str, key: WorkflowKey, note: str) -> None: ...


class LoggingPager:
    """P1: pages are log lines (P7 routes them to the local alert receiver)."""

    def page(self, team: str, key: WorkflowKey, note: str) -> None:
        logger.warning("page team=%s workflow=%s note=%s", team, key, note)


class LoggingApprovals:
    """P1 stub of P3's approval queue: the proposal is recorded on the workflow (by the effect)
    and logged; a person's decision arrives as an ``approved`` or ``rejected`` event."""

    def queue(self, key: WorkflowKey, proposal: dict) -> None:
        logger.info("approval_requested workflow=%s rung=%s amount_minor=%s", key, proposal.get("rung"),
                    proposal.get("amount_minor"))


class LoggingHandoffs:
    """P1 stub of P3's handoff: logged and recorded on the workflow; ``cases.owner`` is unchanged
    until P3 builds the queue a person claims from."""

    def hand_off(self, key: WorkflowKey, priority: str, note: str) -> None:
        logger.info("handoff_requested workflow=%s priority=%s note=%s", key, priority, note)


@dataclass
class Ports:
    remedies: RemedyPort
    approvals: ApprovalPort = field(default_factory=LoggingApprovals)
    handoffs: HandoffPort = field(default_factory=LoggingHandoffs)
    pager: Pager = field(default_factory=LoggingPager)
