"""The named guards, effects and timer actions that reason modules may use (DESIGN §3.3).

A guard reads records only (the order-status projection, the customer's form, packing
exceptions, command results stored on the workflow), never what the model wrote, and returns
True or False. An effect runs in the transition's transaction and writes records: it updates the
workflow's context, enqueues a job, opens another reason's workflow, or calls a port (which only
writes). Nothing here does I/O to another service.

Guards also run in a dry run, on the turn's in-memory copy of a workflow: they must not lock or
write then (``step.dry_run``); the commit evaluates them again under the locks.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from resolvelane.orchestrator.ports import RemedyRequest
from resolvelane.store.cases import order_key

if TYPE_CHECKING:
    from resolvelane.orchestrator.engine import Step

POLICY = Path(__file__).resolve().parent / "policy" / "auto_limits.yaml"
FRESH_FOR = timedelta(minutes=10)        # automatic money decisions need a projection this fresh
STUCK_AFTER_NO_PROGRESS = timedelta(minutes=45)
STUCK_AFTER_ETA = timedelta(minutes=60)
LATE_FORM_AFTER_ETA = timedelta(minutes=15)
CANCEL_WAIT = timedelta(minutes=10)
TRACK_FOR = timedelta(hours=6)          # where_is_my_order stops its progress checks
CANCEL_POLL_FOR = timedelta(hours=24)    # after the hand-off, a late answer is still looked for
STAGE_ORDER = ("placed", "accepted", "picked_up", "delivered")

class RemedyInvalid(Exception):
    """A remedy that must not be issued (nothing to pay); the transition is refused and rolled back."""


GUARDS: dict[str, Callable[["Step"], bool]] = {}
EFFECTS: dict[str, Callable[["Step"], None]] = {}
ACTIONS: dict[str, Callable[["Step"], None]] = {}


def guard(function):
    GUARDS[function.__name__] = function
    return function


def effect(function):
    EFFECTS[function.__name__] = function
    return function


def action(function):
    ACTIONS[function.__name__] = function
    return function


@cache
def policy() -> dict:
    return yaml.safe_load(POLICY.read_text(encoding="utf-8"))


def band_limit(band: str) -> int | None:
    return policy()["limits_minor"].get(band)


def _parse(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value.replace("Z", "+00:00")) if value else None


def stage_reached(order: dict, stage: str) -> datetime | None:
    """When the order reached a stage, from the snapshot's timeline."""
    for entry in order.get("timeline", ()):
        if entry["stage"] == stage:
            return _parse(entry["at"])
    return None


def minutes_late(order: dict, now: datetime) -> float | None:
    eta = _parse(order.get("estimated_delivery_at"))
    if eta is None:
        return None
    arrived = stage_reached(order, "delivered") if order.get("stage") == "delivered" else now
    return (arrived - eta).total_seconds() / 60


def late_credit_minor(minutes: float) -> int:
    credit = 0
    for band in policy()["late_credit_bands_minor"]:
        if minutes >= band["from_minutes"]:
            credit = band["credit_minor"]
    return credit


def _fresh(step: "Step") -> bool:
    row = step.order_row()
    return row is not None and step.now - row.source_ts <= FRESH_FOR


def _auto_common(step: "Step", amount_minor: int) -> bool:
    """Automatic conditions shared by every reason (DESIGN §2.4 conditions 3, 4 and 6). The risk
    band and the 30-day allowance are P3's; the P1 risk port answers from configuration."""
    band = step.risk_band()
    limit = band_limit(band)
    if band not in ("low", "medium") or limit is None or amount_minor <= 0 or amount_minor > limit:
        return False
    if not step.dry_run:
        # One automatic decision per order, checked under the order lock (condition 6, A1 X4). P3
        # moves this to the order ledger; the order key serializes two cases on one order now.
        step.orchestrator.cases.lock(order_key(step.workflow.order_id))
    if step.orchestrator.workflows.v1_refunds_for_order(step.workflow.order_id):
        return False  # v1's refund path already covers the order: a person decides (review finding 11)
    # Every remedy on the order counts, automatic or approved, for any reason: a person decides.
    return not any(remedy["key"] != step.workflow.key
                   for remedy in step.orchestrator.workflows.remedies_for_order(step.workflow.order_id))


# --- guards -----------------------------------------------------------------------------------

@guard
def auto_rules_pass(step: "Step") -> bool:
    """Missing items: the customer's own form, within the window, every item covered by an
    unconsumed packing exception, the amount within the band limit (DESIGN §2.4, A1.1)."""
    form = step.form()
    order = step.order()
    if form is None or order is None or not form.auto_eligible or form.submitted_at > form.eligible_until:
        return False
    shortages = {p.item_id: p.open_qty for p in step.packing_exceptions()}
    if not form.items or any(shortages.get(item_id, 0) < qty for item_id, qty in form.items):
        return False
    return _auto_common(step, step.items_value(form.items))


@guard
def late_band_applies(step: "Step") -> bool:
    order = step.order()
    minutes = minutes_late(order, step.now) if order else None
    return minutes is not None and minutes >= LATE_FORM_AFTER_ETA.total_seconds() / 60


@guard
def late_credit_auto(step: "Step") -> bool:
    """The late form: the timeline agrees (no older than 10 minutes), the credit band applies and is
    within the band limit."""
    form, order = step.form(), step.order()
    if form is None or order is None or not form.auto_eligible or not _fresh(step):
        return False
    minutes = minutes_late(order, step.now)
    return minutes is not None and _auto_common(step, late_credit_minor(minutes))


@guard
def order_delivered(step: "Step") -> bool:
    order = step.order()
    return order is not None and order.get("stage") == "delivered"


@guard
def order_stuck(step: "Step") -> bool:
    order = step.order()
    if order is None or order.get("stage") in ("delivered", "cancelled"):
        return False
    last = max((_parse(entry["at"]) for entry in order.get("timeline", ())), default=None)
    eta = _parse(order.get("estimated_delivery_at"))
    return ((last is not None and step.now - last >= STUCK_AFTER_NO_PROGRESS)
            or (eta is not None and step.now - eta >= STUCK_AFTER_ETA))


@guard
def tracking_over(step: "Step") -> bool:
    return step.now - step.workflow.created_at >= TRACK_FOR


@guard
def eta_overdue(step: "Step") -> bool:
    order = step.order()
    if order is None or order.get("stage") in ("delivered", "cancelled"):
        return False
    eta = _parse(order.get("estimated_delivery_at"))
    return eta is not None and step.now - eta >= LATE_FORM_AFTER_ETA


@guard
def cancel_wait_over(step: "Step") -> bool:
    requested = _parse(step.context.get("cancel", {}).get("requested_at"))
    return requested is not None and step.now - requested >= CANCEL_WAIT


@guard
def cancel_poll_expired(step: "Step") -> bool:
    requested = _parse(step.context.get("cancel", {}).get("requested_at"))
    return requested is not None and step.now - requested >= CANCEL_POLL_FOR


def cancel_result(step: "Step") -> dict:
    """The record that the order is cancelled: the order service's answer to our command, the
    platform's cancel event, or else the projection showing the order cancelled."""
    result = step.last("cancel_cancelled") or step.last("cancelled_by_platform")
    if result:
        return result
    order = step.order() or {}
    if order.get("stage") == "cancelled":
        return {"result": "cancelled", "payment": dict(order.get("payment") or {}), "from": "projection"}
    return {}


@guard
def order_cancelled(step: "Step") -> bool:
    return (step.order() or {}).get("stage") == "cancelled"


@guard
def cancelled_by_others(step: "Step") -> bool:
    """The projection shows the platform or the merchant cancelled the order (what the
    ``cancelled_by_platform`` event says, for a check that runs before that event's job)."""
    order = step.order() or {}
    return order.get("stage") == "cancelled" and order.get("cancelled_by") in ("platform", "merchant")


@guard
def nothing_to_release(step: "Step") -> bool:
    """The cancelled order's payment was refunded or voided already, or its amount is 0: there is
    no remedy to issue or propose (never a second full refund). An answer without the payment
    or its amount is unknown, not 0: it goes on to a person."""
    payment = cancel_result(step).get("payment") or {}
    if payment.get("state") in ("refunded", "voided"):
        return True
    return payment.get("amount_minor") is not None and int(payment["amount_minor"]) <= 0


@guard
def payment_unknown(step: "Step") -> bool:
    """The cancel's record has no payment amount (a real order service may leave it out)."""
    return (cancel_result(step).get("payment") or {}).get("amount_minor") is None


@guard
def already_released(step: "Step") -> bool:
    """Another workflow already asked for the void of this order's hold: one void per order."""
    if not step.dry_run:
        step.orchestrator.cases.lock(order_key(step.workflow.order_id))
    return any(key != step.workflow.key for key in step.orchestrator.workflows.voids_for_order(step.workflow.order_id))


@guard
def hold_uncaptured(step: "Step") -> bool:
    """Rule 0: the order service confirmed the cancel and the payment is still an authorization."""
    result = cancel_result(step)
    return bool(result) and result.get("payment", {}).get("state") == "authorized"


@guard
def captured_refund_auto(step: "Step") -> bool:
    result = cancel_result(step)
    if not result or result.get("payment", {}).get("state") != "captured":
        return False
    return _auto_common(step, int(result["payment"].get("amount_minor", 0)))


@guard
def change_allowed(step: "Step") -> bool:
    """Address and instructions before pickup; items before acceptance; a courier note until delivery."""
    order = step.order()
    if order is None:
        return False
    stage = order.get("stage")
    if stage not in STAGE_ORDER:
        return False
    kind = step.event.payload.get("change", {}).get("kind")
    position = STAGE_ORDER.index(stage)
    limits = {"address": "accepted", "instructions": "accepted", "items": "placed", "courier_note": "picked_up"}
    return kind in limits and position <= STAGE_ORDER.index(limits[kind])


@guard
def unsafe_report(step: "Step") -> bool:
    form = step.form()
    return form is not None and form.details.get("category") == "unsafe"


@guard
def unauthenticated_contact(step: "Step") -> bool:
    return bool(step.context.get("unauthenticated"))


# --- effects ------------------------------------------------------------------------------------

def _request(step: "Step", rung: str, amount_minor: int, decided_by: str, tier: str, evidence: dict,
             items: tuple = ()) -> RemedyRequest:
    order = step.order() or {}
    return RemedyRequest(request_id=str(step.request_id()), case_id=step.workflow.case_id,
                         reason=step.workflow.reason, instance=step.workflow.instance,
                         order_id=step.workflow.order_id or "", customer_id=step.customer_id(), rung=rung,
                         amount_minor=amount_minor, currency=order.get("currency", "USD"), decided_by=decided_by,
                         tier=tier, evidence=evidence, items=items)


def _issue(step: "Step", request: RemedyRequest) -> None:
    if request.amount_minor <= 0:
        raise RemedyInvalid(f"a {request.rung} of {request.amount_minor} is not a remedy")
    step.context["remedy"] = {"request_id": request.request_id, "rung": request.rung,
                              "amount_minor": request.amount_minor, "currency": request.currency,
                              "decided_by": request.decided_by, "tier": request.tier, "state": "effect_pending",
                              "items": [list(item) for item in request.items]}
    if request.tier == "AUTO" and request.rung != "void":
        step.context["auto_decision"] = True
    step.orchestrator.ports.remedies.issue(request)


@effect
def issue_auto_remedy(step: "Step") -> None:
    reason = step.workflow.reason
    if reason == "missing_items":
        form = step.form()
        for item_id, qty in form.items:
            if not step.orchestrator.workflows.consume_packing_exception(step.workflow.case_id,
                                                                         step.workflow.order_id, item_id, qty):
                raise RuntimeError(f"packing exception for {item_id} was consumed meanwhile")
        items = tuple((item_id, qty, step.item_price(item_id) * qty) for item_id, qty in form.items)
        request = _request(step, "credit", step.items_value(form.items), "system:auto", "AUTO",
                           {"kind": "packing_exception", "form_id": str(form.form_id)}, items)
    elif reason == "late":
        minutes = minutes_late(step.order(), step.now)
        request = _request(step, "credit", late_credit_minor(minutes), "system:auto", "AUTO",
                           {"kind": "timeline", "minutes_late": round(minutes, 1),
                            "form_id": str(step.form().form_id)})
    elif reason == "cancellation":
        result = cancel_result(step)
        request = _request(step, "full_refund", int(result["payment"]["amount_minor"]), "system:auto", "AUTO",
                           {"kind": "order_cancel_result", "command_id": step.context.get("cancel", {}).get("command_id")})
    else:
        raise RuntimeError(f"no automatic remedy for {reason}")
    _issue(step, request)


@effect
def issue_void(step: "Step") -> None:
    """Rule 0: void the uncaptured hold at any amount; no money moves, no allowance is used."""
    result = cancel_result(step)
    _issue(step, _request(step, "void", int(result["payment"]["amount_minor"]), "system:auto", "AUTO",
                          {"kind": "order_cancel_result",
                           "command_id": step.context.get("cancel", {}).get("command_id")}))


@effect
def queue_for_approval(step: "Step") -> None:
    proposal = step.proposal()
    step.context["proposal"] = proposal
    step.orchestrator.ports.approvals.queue(step.workflow.key, proposal)


@effect
def queue_refused_remedy(step: "Step") -> None:
    """The wallet or payment service refused the effect: give back what the automatic decision
    consumed (A16.2) and ask a person to decide on the same rung and amount."""
    remedy = dict(step.context.get("remedy") or {})
    if remedy.get("decided_by") == "system:auto":
        for item_id, qty, _value in remedy.get("items") or ():
            step.orchestrator.workflows.release_packing_exception(step.workflow.case_id, step.workflow.order_id,
                                                                  item_id, qty)
    proposal = {**step.proposal(), **{key: remedy[key] for key in ("rung", "amount_minor") if key in remedy},
                "refused_request_id": remedy.get("request_id")}
    step.context["proposal"] = proposal
    step.orchestrator.ports.approvals.queue(step.workflow.key, proposal)


@effect
def issue_remedy(step: "Step") -> None:
    """After a person approved: the approved amount and rung come from the approval record."""
    proposal = dict(step.context.get("proposal") or {})
    proposal.update({key: step.event.payload[key] for key in ("rung", "amount_minor") if key in step.event.payload})
    _issue(step, _request(step, proposal.get("rung", "credit"), int(proposal.get("amount_minor", 0)),
                          step.event.actor, "SINGLE", {"kind": "approval"}))


@effect
def close_unresolved(step: "Step") -> None:
    step.context["closed_unresolved"] = True


def _hand_off(step: "Step", priority: str, note: str) -> None:
    step.context["handoff"] = {"priority": priority, "note": note, "at": step.now.isoformat()}
    step.orchestrator.ports.handoffs.hand_off(step.workflow.key, priority, note)


@effect
def hand_off(step: "Step") -> None:
    _hand_off(step, step.machine.priority, f"{step.workflow.reason}: a person is needed")


@effect
def queue_unknown_payment(step: "Step") -> None:
    """The cancelled order's payment is unknown: a person decides, and the case is in their queue."""
    step.context["payment_unknown"] = True
    queue_for_approval(step)
    _hand_off(step, step.machine.priority, f"{step.workflow.reason}: the order was cancelled, but the answer had "
                                           "no payment amount; check the payment before deciding")


@effect
def hand_off_safety(step: "Step") -> None:
    _hand_off(step, "SAFETY", f"{step.workflow.reason}: safety")


@effect
def hand_off_identity(step: "Step") -> None:
    _hand_off(step, "GENERAL", "account: identity support (unauthenticated contact)")


@effect
def escalate_dispatch(step: "Step") -> None:
    step.context["dispatch_escalation"] = {"at": step.now.isoformat()}
    step.orchestrator.ports.pager.page("logistics", step.workflow.key, "order stuck")
    step.orchestrator.open_later(step, "late")


@effect
def open_late(step: "Step") -> None:
    step.orchestrator.open_later(step, "late")


@effect
def open_cancellation(step: "Step") -> None:
    step.orchestrator.open_later(step, "cancellation")


@effect
def open_where_is_my_order(step: "Step") -> None:
    step.orchestrator.open_later(step, "where_is_my_order")


@effect
def log_courier_report(step: "Step") -> None:
    step.context["courier_report"] = {"form_id": str(step.form().form_id) if step.form() else None}


@effect
def request_cancel(step: "Step") -> None:
    """The conditional cancel (A1.2): a command with its own ID, sent by a worker."""
    command_id = str(step.request_id())
    step.context["cancel"] = {"command_id": command_id, "requested_at": step.now.isoformat(),
                              "request_ref": str(step.event.event_id)}
    step.orchestrator.jobs.enqueue("order_command", {**step.job_target(), "operation": "cancel",
                                                     "command_id": command_id, "order_id": step.workflow.order_id,
                                                     "requested_by": step.customer_id()},
                                   dedup_key=f"order_command:{command_id}")


@effect
def poll_cancel(step: "Step") -> None:
    command_id = step.context.get("cancel", {}).get("command_id")
    step.orchestrator.jobs.enqueue("order_command", {**step.job_target(), "operation": "poll_cancel",
                                                     "command_id": command_id, "order_id": step.workflow.order_id,
                                                     "requested_by": step.customer_id()},
                                   dedup_key=f"order_command:{command_id}:poll:{step.workflow.version}")


@effect
def request_order_change(step: "Step") -> None:
    command_id = str(step.request_id())
    change = dict(step.event.payload.get("change", {}))
    step.context["change"] = {"command_id": command_id, **change}
    step.orchestrator.jobs.enqueue("order_command", {**step.job_target(), "operation": "change",
                                                     "command_id": command_id, "order_id": step.workflow.order_id,
                                                     "change": change},
                                   dedup_key=f"order_command:{command_id}")


# --- one-shot timer actions ------------------------------------------------------------------------

def _once(step: "Step", name: str, team: str, note: str) -> None:
    done = step.context.setdefault("actions_done", [])
    if name in done:
        return
    done.append(name)
    step.orchestrator.ports.pager.page(team, step.workflow.key, note)


@action
def page_payments_once(step: "Step") -> None:
    _once(step, "page_payments_once", "payments", "remedy unconfirmed for 30 minutes")


@action
def page_lead_once(step: "Step") -> None:
    if step.workflow.sla_breached_at is None:
        step.sla_breached = True
    _once(step, "page_lead_once", "lead", "approval waiting for 30 minutes")


@action
def page_orders_once(step: "Step") -> None:
    _once(step, "page_orders_once", "orders", "order command unanswered")
