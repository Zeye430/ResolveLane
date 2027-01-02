"""Structured inputs that become workflow events: forms, buttons, approvals (DESIGN §2.4, A11).

Each input is checked against records before it becomes an event, in the unit of work that
applies it: the case belongs to the customer, the workflow is live, the order is the workflow's
order and belongs to the customer, the items were in that order. The event ID is derived from
the input's own ID, so a retried submission or press applies once; a form ID already used for a
different form is refused (409).
"""

from __future__ import annotations

import uuid
from datetime import timedelta

from resolvelane.domain.workflow import ClaimForm, Event, Transitioned, WorkflowKey, event_id_for
from resolvelane.orchestrator.engine import Orchestrator
from resolvelane.orchestrator.rules import stage_reached
from resolvelane.store.cases import case_key

# Customer buttons and the events they produce.
ACTIONS = {
    "cancel": "cancel_pressed",
    "confirm_change": "change_confirmed",
    "partial_refund": "partial_refund_requested",
    "ask_for_review": "review_requested",
    "dispute": "dispute_raised",
    "account_change": "account_change_requested",
    "done": "customer_done",
}


# Claims about items: their form must name at least one (late, never_arrived and courier forms need none).
ITEM_CLAIMS = frozenset({"missing_items", "wrong_items", "quality_damage"})


class InputRefused(Exception):
    """The input does not match the records; nothing was applied."""


class NotFound(InputRefused):
    """The case or workflow does not exist, or belongs to someone else (the API answers 404)."""


def _live_workflow(orchestrator: Orchestrator, customer_id: str, key: WorkflowKey):
    if orchestrator.workflows.case_customer(key.case_id) != customer_id:
        raise NotFound("no such case")
    workflow = orchestrator.workflows.workflow(key, lock=True)
    if workflow is None:
        raise NotFound("no such workflow")
    return workflow


def select_order(orchestrator: Orchestrator, customer_id: str, key: WorkflowKey, order_id: str,
                 action_id: str) -> list[Transitioned]:
    """The customer picked the order on the help screen: the same check as the select_order tool."""
    with orchestrator.cases.write(case_key(key.case_id)):
        _live_workflow(orchestrator, customer_id, key)
        order = orchestrator.workflows.order_status(order_id)
        if order is None or order.customer_id != customer_id:
            raise NotFound("no such order")
        return orchestrator.apply(key, Event("order_identified", "customer_action",
                                             event_id_for("action", key.case_id, action_id),
                                             {"order_id": order_id}, actor=customer_id))


def submit_form(orchestrator: Orchestrator, customer_id: str, key: WorkflowKey, form_id: uuid.UUID,
                items: list[tuple[str, int]], *, photo_key: str | None = None,
                details: dict | None = None) -> list[Transitioned]:
    """Store the customer's form and apply ``form_submitted``. Items must come from the order;
    the window (48 h after delivery by default) decides whether the form can support an
    automatic decision."""
    with orchestrator.cases.write(case_key(key.case_id)):
        workflow = _live_workflow(orchestrator, customer_id, key)
        machine = orchestrator.machine(workflow.reason)
        if workflow.order_id is None:
            raise InputRefused("the workflow has no order yet")
        order = orchestrator.workflows.order_status(workflow.order_id)
        if order is None or order.customer_id != customer_id:
            raise NotFound("no such order")
        if key.reason in ITEM_CLAIMS and not items:
            raise InputRefused("pick at least one item")
        ordered = {item["item_id"]: int(item["quantity"]) for item in order.snapshot.get("items", ())}
        seen: dict[str, int] = {}
        for item_id, qty in items:
            if item_id not in ordered or qty <= 0:
                raise InputRefused(f"item {item_id!r} is not in the order")
            seen[item_id] = seen.get(item_id, 0) + qty
            if seen[item_id] > ordered[item_id]:
                raise InputRefused(f"more {item_id!r} than were ordered")
        now = orchestrator.cases.clock()
        delivered_at = stage_reached(order.snapshot, "delivered")
        placed_at = stage_reached(order.snapshot, "placed")
        window_from = delivered_at or placed_at or now
        eligible_until = window_from + timedelta(hours=machine.window_hours)
        form = ClaimForm(form_id=form_id, case_id=key.case_id, reason=key.reason, instance=key.instance,
                         order_id=workflow.order_id, kind=machine.form_kind or f"{key.reason}_form",
                         items=tuple(sorted(seen.items())), submitted_at=now, eligible_until=eligible_until,
                         auto_eligible=delivered_at is not None and now <= eligible_until,
                         delivered_at=delivered_at, photo_key=photo_key, details=dict(details or {}))
        if not orchestrator.workflows.insert_form(form):
            # A retried submission finds its form stored, and the event below is a duplicate. An
            # ID that belongs to another claim, or to other items, is refused: the stored form's
            # items and time would otherwise count for this one.
            stored = orchestrator.workflows.form(form_id)
            same = (stored.case_id, stored.reason, stored.instance, stored.order_id, tuple(stored.items))
            if same != (key.case_id, key.reason, key.instance, workflow.order_id, form.items):
                raise InputRefused("this form ID was already used for another form")
        return orchestrator.apply(key, Event("form_submitted", "form", event_id_for("form", form_id),
                                             {"form_id": str(form_id)}, actor=customer_id))


def press(orchestrator: Orchestrator, customer_id: str, key: WorkflowKey, action: str, action_id: str,
          payload: dict | None = None) -> list[Transitioned]:
    """A structured customer button."""
    if action not in ACTIONS:
        raise InputRefused(f"unknown action {action!r}")
    with orchestrator.cases.write(case_key(key.case_id)):
        _live_workflow(orchestrator, customer_id, key)
        event_id = event_id_for("action", key.case_id, action_id)
        earlier = orchestrator.workflows.event_kind(key, event_id)
        if earlier is not None and earlier != ACTIONS[action]:
            # A retry presses the same button; another button under the same ID is a client bug.
            raise InputRefused("this action ID was already used for another action")
        return orchestrator.apply(key, Event(ACTIONS[action], "customer_action", event_id,
                                             dict(payload or {}), actor=customer_id))


def decide(orchestrator: Orchestrator, key: WorkflowKey, approver: str, approved: bool, decision_id: str,
           amount_minor: int | None = None, rung: str | None = None) -> list[Transitioned]:
    """A person's decision on a queued proposal. P3 puts the desk, roles, tiers and no
    self-approval in front of this; P1 only turns the decision into the event."""
    payload = {key_: value for key_, value in (("amount_minor", amount_minor), ("rung", rung)) if value is not None}
    return orchestrator.deliver(key, Event("approved" if approved else "rejected", "approval",
                                           event_id_for("decision", decision_id), payload, actor=approver))


def staff_close(orchestrator: Orchestrator, key: WorkflowKey, staff_id: str, action_id: str) -> list[Transitioned]:
    return orchestrator.deliver(key, Event("staff_closed", "staff", event_id_for("staff", action_id), actor=staff_id))


def command_result(orchestrator: Orchestrator, key: WorkflowKey, kind: str, command_id: str, outcome: str,
                   payload: dict | None = None) -> list[Transitioned]:
    """The outcome of an effect, recorded by the worker that ran it."""
    return orchestrator.deliver(key, Event(kind, "command_result", event_id_for("result", command_id, outcome),
                                           dict(payload or {}), actor="system:worker"))
