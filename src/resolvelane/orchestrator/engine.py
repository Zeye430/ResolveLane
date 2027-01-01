"""The case orchestrator: applies events to per-reason workflows (DESIGN §3.3, Appendix A9).

Every method that changes a workflow runs inside the caller's ``cases.write(case_key(...))`` unit
of work, so a transition commits with its cause, under the case lock. ``apply`` then:

1. locks the workflow row (after the case, in (reason, instance) order when there are several);
2. claims the event for that workflow (``workflow_events``, ON CONFLICT DO NOTHING): a duplicate
   stops here, before any effect, and one source event can fan out to several workflows;
3. finds the transitions for the current state and event and takes the first whose guard passes,
   evaluated against records only;
4. writes the new state with ``version + 1``, appends the transition, re-arms or clears the
   state's timer (a new ``timer_version``) and runs the effect, all in the same transaction;
5. emits the state's entry event (``evaluated``) in the same transaction, if it has one.

An event that matches no transition, or reaches a terminal workflow, goes to
``workflow_ignored_events``; nothing changes. An event from a source the catalogue does not list
for it (for example a model claiming ``order_identified``) is refused outright.
"""

from __future__ import annotations

import copy
import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from resolvelane import metrics
from resolvelane.domain.workflow import (ClaimForm, Event, OrderStatusRow, PackingException, Transitioned, Workflow,
                                         WorkflowKey, event_id_for)
from resolvelane.orchestrator.machine import EVENTS, Machine, load_reasons
from resolvelane.orchestrator.ports import Ports
from resolvelane.orchestrator.rules import ACTIONS, EFFECTS, GUARDS
from resolvelane.store import CaseStore
from resolvelane.store.cases import case_key, order_key
from resolvelane.store.jobs import JobStore
from resolvelane.store.workflows import WorkflowStore

logger = logging.getLogger("resolvelane.orchestrator")

RELEASE = "p1"
FOLLOW_UP_WINDOW = timedelta(days=7)
# States in which something is outstanding with another service or a person: a case with a
# workflow here cannot close (Appendix A16.3).
OPEN_COMMAND_STATES = frozenset({"remedy_pending", "awaiting_approval", "cancel_requested", "cancel_pending",
                                 "cancel_timed_out", "change_requested"})


class EventRefused(Exception):
    """The event does not come from a source allowed to produce it."""


class CaseHasOpenCommand(Exception):
    def __init__(self, blockers: list[str]):
        super().__init__("the case has an open command or approval: " + ", ".join(blockers))
        self.blockers = blockers


@dataclass
class Step:
    """What a guard, effect or timer action sees: the workflow, the event, the time and records."""
    orchestrator: "Orchestrator"
    machine: Machine
    workflow: Workflow
    event: Event
    now: datetime
    context: dict
    dry_run: bool = False
    sla_breached: bool = False
    _cache: dict = field(default_factory=dict)

    def _cached(self, name: str, load: Callable):
        if name not in self._cache:
            self._cache[name] = load()
        return self._cache[name]

    def order_row(self) -> OrderStatusRow | None:
        order_id = self.workflow.order_id
        return self._cached("order", lambda: self.orchestrator.workflows.order_status(order_id) if order_id else None)

    def order(self) -> dict | None:
        row = self.order_row()
        return row.snapshot if row else None

    def form(self) -> ClaimForm | None:
        form_id = self.event.payload.get("form_id") or self.context.get("form_id")
        return self._cached("form", lambda: self.orchestrator.workflows.form(form_id) if form_id else None)

    def packing_exceptions(self) -> list[PackingException]:
        return self._cached("packing", lambda: self.orchestrator.workflows.packing_exceptions(self.workflow.order_id))

    def item_price(self, item_id: str) -> int:
        for item in (self.order() or {}).get("items", ()):
            if item["item_id"] == item_id:
                return int(item["unit_price_minor"])
        raise KeyError(item_id)

    def items_value(self, items) -> int:
        return sum(self.item_price(item_id) * qty for item_id, qty in items)

    def customer_id(self) -> str:
        return self._cached("customer", lambda: self.orchestrator.workflows.case_customer(self.workflow.case_id))

    def risk_band(self) -> str:
        return self.orchestrator.risk_band(self.customer_id())

    def last(self, kind: str) -> dict | None:
        return self.context.get("events", {}).get(kind)

    def request_id(self) -> uuid.UUID:
        """Stable for this transition: a retried delivery of the same event gets the same ID."""
        return event_id_for("request", self.workflow.key, self.workflow.version, self.event.event_id)

    def job_target(self) -> dict:
        key = self.workflow.key
        return {"case_id": key.case_id, "reason": key.reason, "instance": key.instance}

    def proposal(self) -> dict:
        """What a person is asked to approve, from records."""
        reason = self.workflow.reason
        form = self.form()
        order = self.order() or {}
        if reason in ("missing_items", "wrong_items", "quality_damage") and form is not None:
            return {"rung": "credit", "amount_minor": self.items_value(form.items),
                    "items": [list(item) for item in form.items], "form_id": str(form.form_id)}
        if reason == "never_arrived":
            return {"rung": "full_refund", "amount_minor": int(order.get("total_minor", 0)),
                    "form_id": str(form.form_id) if form else None}
        if reason == "late":
            if self.event.kind == "partial_refund_requested":
                return {"rung": "partial_refund", "amount_minor": int(self.event.payload.get("amount_minor", 0))}
            from resolvelane.orchestrator.rules import late_credit_minor, minutes_late
            minutes = minutes_late(order, self.now) if order else None
            return {"rung": "credit", "amount_minor": late_credit_minor(minutes) if minutes is not None else 0}
        if reason == "cancellation":
            from resolvelane.orchestrator.rules import cancel_result
            result = cancel_result(self)
            payment = result.get("payment", {})
            return {"rung": "full_refund", "amount_minor": int(payment.get("amount_minor", order.get("total_minor", 0)))}
        return {"rung": "apology", "amount_minor": 0}


def _absorb(workflow: Workflow, event: Event) -> Workflow:
    """The workflow as the event's records make it: the identified order, the submitted form, and
    the latest payload of each event kind (command results, order stages)."""
    context = copy.deepcopy(workflow.context)
    order_id = workflow.order_id
    if event.kind == "order_identified" and event.payload.get("order_id"):
        order_id = event.payload["order_id"]
    if event.payload.get("form_id"):
        context["form_id"] = str(event.payload["form_id"])
    if event.payload:
        context.setdefault("events", {})[event.kind] = event.payload
    return workflow.with_(order_id=order_id, context=context)


class Orchestrator:
    def __init__(self, cases: CaseStore, ports: Ports, machines: dict[str, Machine] | None = None,
                 release: str = RELEASE, risk_band: Callable[[str], str] | None = None):
        self.cases = cases
        self.ports = ports
        self.machines = machines if machines is not None else load_reasons()
        self.release = release
        self.workflows = WorkflowStore(cases)
        self.jobs = JobStore(cases)
        # P3 computes the risk band from account age, refunds and screening; P1 answers "low".
        self._risk_band = risk_band or (lambda customer_id: "low")

    def risk_band(self, customer_id: str) -> str:
        return self._risk_band(customer_id)

    def machine(self, reason: str) -> Machine:
        return self.machines[reason]

    # --- opening workflows --------------------------------------------------------------------

    def open(self, case_id: str, reason: str, *, order_id: str | None = None, context: dict | None = None,
             actor: str = "system") -> tuple[Workflow, list[Transitioned]]:
        """The case's live workflow for the reason, or a new instance (a follow-up on a closed one
        within 7 days links to it). Idempotent: a second call returns the live instance."""
        self.cases.require_case_lock(case_id)
        machine = self.machines[reason]
        latest = self.workflows.latest_instance(case_id, reason)
        if latest is not None and not latest.terminal:
            return latest, []
        now = self.cases.clock()
        follows = latest.instance if latest is not None and now - latest.updated_at <= FOLLOW_UP_WINDOW else None
        workflow = Workflow(case_id=case_id, reason=reason, instance=(latest.instance + 1) if latest else 1,
                            state=machine.initial, version=0, release=self.release, terminal=False,
                            order_id=order_id, context=dict(context or {}), created_at=now, updated_at=now,
                            follows_instance=follows)
        workflow = self._arm_timer(machine, workflow, now)
        self.workflows.insert_workflow(workflow)
        metrics.WORKFLOW_EVENTS.labels(reason, "opened").inc()
        logger.info("workflow_opened workflow=%s state=%s order=%s", workflow.key, workflow.state, order_id)
        results: list[Transitioned] = []
        entry = machine.on_entry.get(workflow.state)
        if entry:
            results = self.apply(workflow.key, Event(entry, "internal", event_id_for(workflow.key, 0, entry),
                                                     actor=actor))
            workflow = self.workflows.workflow(workflow.key)
        return workflow, results

    def open_later(self, step: Step, reason: str) -> None:
        """An effect that opens another reason's workflow for the same case and order."""
        if step.dry_run:
            return
        workflow, _ = self.open(step.workflow.case_id, reason, order_id=step.workflow.order_id)
        machine = self.machines[reason]
        if step.workflow.order_id and machine.transitions_for(workflow.state, "order_identified"):
            # The order is already known from the workflow that opened this one: identify it here
            # too, so the customer is not asked again (from the record, never from the model).
            self.apply(workflow.key, Event("order_identified", "internal",
                                           event_id_for(workflow.key, "opened_by", step.workflow.key),
                                           {"order_id": step.workflow.order_id}, actor="system"))

    # --- applying events -----------------------------------------------------------------------

    def apply(self, key: WorkflowKey, event: Event) -> list[Transitioned]:
        self.cases.require_case_lock(key.case_id)
        sources = EVENTS.get(event.kind)
        if sources is None or event.source not in sources:
            metrics.WORKFLOW_EVENTS.labels(key.reason, "refused").inc()
            raise EventRefused(f"{event.kind} cannot come from {event.source}")
        order_id = event.payload.get("order_id") if event.kind == "order_identified" else None
        if order_id:
            # Receipt -> case -> order: hold the order while its projection is read and the
            # workflow takes the order, so the consumer projecting an event for it either commits
            # first (and this reads it) or waits and then finds this workflow open for the order.
            with self.cases.write(order_key(str(order_id))):
                return self._apply(key, event)
        return self._apply(key, event)

    def _apply(self, key: WorkflowKey, event: Event) -> list[Transitioned]:
        workflow = self.workflows.workflow(key, lock=True)
        if workflow is None:
            return [Transitioned(key, event.kind, "missing")]
        now = self.cases.clock()
        if not self.workflows.claim_event(key, event.event_id, event.kind, event.source, now):
            metrics.WORKFLOW_EVENTS.labels(key.reason, "duplicate").inc()
            return [Transitioned(key, event.kind, "duplicate", workflow.state, workflow.state)]
        machine = self.machines[workflow.reason]
        if workflow.terminal:
            self.workflows.ignore_event(key, event.event_id, event.kind, workflow.state, now)
            metrics.WORKFLOW_EVENTS.labels(key.reason, "ignored").inc()
            return [Transitioned(key, event.kind, "terminal", workflow.state, workflow.state)]
        absorbed = _absorb(workflow, event)
        chosen = self._choose(machine, absorbed, event, now, dry_run=False)
        if chosen is None:
            self.workflows.ignore_event(key, event.event_id, event.kind, workflow.state, now)
            metrics.WORKFLOW_EVENTS.labels(key.reason, "ignored").inc()
            logger.info("workflow_event_ignored workflow=%s state=%s event=%s", key, workflow.state, event.kind)
            return [Transitioned(key, event.kind, "ignored", workflow.state, workflow.state)]
        moved = absorbed.with_(state=chosen.target, version=workflow.version + 1,
                               terminal=machine.is_terminal(chosen.target), updated_at=now)
        moved = self._arm_timer(machine, moved, now)
        step = Step(self, machine, moved, event, now, context=moved.context)
        if chosen.effect:
            EFFECTS[chosen.effect](step)
        self._record_outcome(event, step.context)
        moved = moved.with_(context=step.context)
        self.workflows.update_workflow(moved)
        self.workflows.append_transition(key, moved.version, workflow.state, moved.state, event.event_id, event.kind,
                                         event.actor, now)
        metrics.WORKFLOW_EVENTS.labels(key.reason, "moved").inc()
        logger.info("workflow_transition workflow=%s %s --%s--> %s effect=%s version=%d", key, workflow.state,
                    event.kind, moved.state, chosen.effect or "-", moved.version)
        results = [Transitioned(key, event.kind, "moved", workflow.state, moved.state, chosen.effect)]
        entry = machine.on_entry.get(moved.state)
        if entry:
            results += self.apply(key, Event(entry, "internal", event_id_for(key, moved.version, entry)))
        return results

    def _choose(self, machine: Machine, workflow: Workflow, event: Event, now: datetime, dry_run: bool):
        step = Step(self, machine, workflow, event, now, context=copy.deepcopy(workflow.context), dry_run=dry_run)
        for transition in machine.transitions_for(workflow.state, event.kind):
            if transition.guard is None or GUARDS[transition.guard](step):
                return transition
        return None

    @staticmethod
    def _record_outcome(event: Event, context: dict) -> None:
        remedy = context.get("remedy")
        if remedy is None:
            return
        if event.kind == "effect_confirmed":
            remedy["state"] = "issued"
        elif event.kind == "effect_refused":
            remedy["state"] = "effect_refused"
            context.pop("auto_decision", None)

    @staticmethod
    def _arm_timer(machine: Machine, workflow: Workflow, now: datetime) -> Workflow:
        timer = machine.timers.get(workflow.state)
        if timer is None:
            return workflow.with_(timer_at=None, timer_event=None, timer_action=None)
        return workflow.with_(timer_at=now + timer.after, timer_event=timer.event, timer_action=timer.action,
                              timer_version=workflow.timer_version + 1)

    def simulate(self, workflow: Workflow, event: Event) -> Workflow | None:
        """The workflow after the event, in memory, without effects (a turn's plan, A9.3): guards are
        evaluated on current records; entry events follow. None if the event would be ignored."""
        sources = EVENTS.get(event.kind)
        if sources is None or event.source not in sources or workflow.terminal:
            return None
        machine = self.machines[workflow.reason]
        now = self.cases.clock()
        absorbed = _absorb(workflow, event)
        chosen = self._choose(machine, absorbed, event, now, dry_run=True)
        if chosen is None:
            return None
        moved = absorbed.with_(state=chosen.target, version=workflow.version + 1,
                               terminal=machine.is_terminal(chosen.target))
        entry = machine.on_entry.get(moved.state)
        if entry:
            after = self.simulate(moved, Event(entry, "internal", event_id_for(moved.key, moved.version, entry)))
            return after or moved
        return moved

    # --- timers ---------------------------------------------------------------------------------

    def fire_timer(self, key: WorkflowKey, timer_version: int) -> list[Transitioned]:
        """Inside write(case_key): act only if the timer is still the one that was found due."""
        self.cases.require_case_lock(key.case_id)
        workflow = self.workflows.workflow(key, lock=True)
        now = self.cases.clock()
        if (workflow is None or workflow.timer_version != timer_version or workflow.timer_at is None
                or workflow.timer_at > now):
            metrics.WORKFLOW_EVENTS.labels(key.reason, "stale_timer").inc()
            return [Transitioned(key, "timer", "stale_timer")]
        machine = self.machines[workflow.reason]
        if workflow.timer_action is not None:
            step = Step(self, machine, workflow, Event("timer_action", "timer"), now,
                        context=copy.deepcopy(workflow.context))
            ACTIONS[workflow.timer_action](step)
            self.workflows.update_workflow(workflow.with_(
                context=step.context, timer_at=None, timer_event=None, timer_action=None, updated_at=now,
                sla_breached_at=workflow.sla_breached_at or (now if step.sla_breached else None)))
            return [Transitioned(key, workflow.timer_action, "action", workflow.state, workflow.state)]
        results = self.apply(key, Event(workflow.timer_event, "timer", event_id_for(key, "timer", timer_version)))
        if results[0].outcome != "moved":
            current = self.workflows.workflow(key, lock=True)
            self.workflows.update_workflow(current.with_(timer_at=None, timer_event=None, timer_action=None,
                                                         updated_at=now))
        return results

    def sweep_timers(self, now: datetime, limit: int = 100) -> int:
        """Find due timers without locks and enqueue one job per (workflow, timer_version). The
        dedup key's shape is what ``due_timers`` uses to skip timers whose job exists."""
        queued = 0
        for key, version in self.workflows.due_timers(now, limit):
            queued += self.jobs.enqueue("workflow_timer", {"case_id": key.case_id, "reason": key.reason,
                                                           "instance": key.instance, "timer_version": version},
                                        dedup_key=f"timer:{key}:{version}")
        return queued

    # --- conveniences that open their own unit of work ------------------------------------------

    def deliver(self, key: WorkflowKey, event: Event) -> list[Transitioned]:
        with self.cases.write(case_key(key.case_id)):
            return self.apply(key, event)

    def deliver_timer(self, key: WorkflowKey, timer_version: int) -> list[Transitioned]:
        with self.cases.write(case_key(key.case_id)):
            return self.fire_timer(key, timer_version)

    # --- reads -------------------------------------------------------------------------------------

    def auto_decision_exists(self, order_id: str | None, exclude: WorkflowKey | None = None) -> bool:
        if order_id is None:
            return False
        return any(key != exclude for key in self.workflows.auto_decisions(order_id))

    def blockers(self, case_id: str) -> list[str]:
        """Why the case cannot close now: workflows waiting on a command, an effect or an approval."""
        return [f"{workflow.reason}/{workflow.instance}:{workflow.state}"
                for workflow in self.workflows.workflows(case_id)
                if not workflow.terminal and (workflow.state in OPEN_COMMAND_STATES
                                              or workflow.context.get("remedy", {}).get("state") == "effect_pending")]

    def close_case(self, case_id: str, actor: str = "system") -> None:
        """Inside write(case_key): refuse while a command or approval of the case is open (A16.3),
        else close every live workflow of the case, each with a recorded ``case_closed``
        transition, so none of them acts on the resolved case later (a form, a timer)."""
        self.cases.require_case_lock(case_id)
        live = [workflow for workflow in self.workflows.workflows(case_id, lock=True) if not workflow.terminal]
        blockers = self.blockers(case_id)
        if blockers:
            raise CaseHasOpenCommand(blockers)
        now = self.cases.clock()
        for workflow in live:
            machine = self.machines[workflow.reason]
            target = "closed" if "closed" in machine.terminal else sorted(machine.terminal)[0]
            event_id = event_id_for(workflow.key, "case_closed", workflow.version)
            self.workflows.claim_event(workflow.key, event_id, "case_closed", "staff", now)
            moved = workflow.with_(state=target, version=workflow.version + 1, terminal=True, updated_at=now,
                                   timer_at=None, timer_event=None, timer_action=None)
            self.workflows.update_workflow(moved)
            self.workflows.append_transition(workflow.key, moved.version, workflow.state, target, event_id,
                                             "case_closed", actor, now)
            metrics.WORKFLOW_EVENTS.labels(workflow.reason, "moved").inc()
            logger.info("workflow_transition workflow=%s %s --case_closed--> %s version=%d", workflow.key,
                        workflow.state, target, moved.version)
