"""A chat turn's part in the reason workflows (DESIGN §3.3, Appendix A9.3, A12.0).

The chat turn (``support_chat``) calls this in its phases:

- **plan**, in phase 2 with no lock: classify the message (the reason the customer picked, else
  v1's recognition, else keywords), take the case's live workflow per reason (or a new one, in
  memory), and let the workflow agent call its state's tools. Events from tool results move the
  in-memory copy only (``Orchestrator.simulate``), so later calls see the next state's tools.
- **commit**, in phase 3 inside the case's unit of work: open the workflows, replay the planned
  events through ``Orchestrator.apply``, which checks each again against current records (an event
  the current state does not take is ignored), and apply a request for a person to the owner.
- **accept**, in the same unit of work as the stored message: the ``input_signals`` row with the
  keyword results and the ``screen_input`` job. It is written whoever owns the case, so a turn
  that is suppressed or never finishes cannot lose a safety signal.

``screen`` is the ``screen_input`` job: it classifies the input (a model call, outside any
transaction), records the result, and acts on it whatever the owner is: a request for a person
moves an AI-owned case to the queue, and every reason found opens its workflow (safety opens
``allergy_safety``, whose entry pages the safety team).
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from resolvelane.domain.workflow import Event, InputSignal, Job, Workflow
from resolvelane.orchestrator.agent import AgentView, ToolBox, ToolCall, ToolResult, WorkflowAgent
from resolvelane.orchestrator.classifier import Classification, ReasonClassifier, from_v1_issues, keyword_signals
from resolvelane.orchestrator.engine import EventRefused, Orchestrator
from resolvelane.orchestrator.ports import LoggingPager, Pager, Ports
from resolvelane.orchestrator.stub_effects import JobRemedies
from resolvelane.store import CaseStore
from resolvelane.store.cases import case_key
from resolvelane.store.jobs import JobStore
from resolvelane.store.workflows import WorkflowStore

logger = logging.getLogger("resolvelane.workflow_turn")

MAX_ROUNDS = 4          # tool rounds per workflow per turn
SCREEN_JOB = "screen_input"
# Reasons whose workflow decides a remedy itself (its machine reaches remedy_pending).
MONEY_REASONS = frozenset({"missing_items", "wrong_items", "quality_damage", "never_arrived", "late",
                           "cancellation"})


@dataclass(frozen=True)
class PlannedWorkflow:
    reason: str
    start: Workflow                     # as read in phase 2 (instance 0: not opened yet)
    planned: Workflow                   # after the planned events, in memory
    events: tuple[Event, ...]
    results: tuple[ToolResult, ...]
    human_requested: bool = False


@dataclass(frozen=True)
class TurnPlan:
    turn_id: str
    classification: Classification
    workflows: tuple[PlannedWorkflow, ...] = ()
    agent_ran: bool = False

    @property
    def reasons(self) -> tuple[str, ...]:
        return self.classification.reasons


@dataclass(frozen=True)
class TurnOutcome:
    workflows: tuple[Workflow, ...]
    reply: str | None                   # the state templates, when the agent ran
    applied: tuple[tuple[str, str], ...] = field(default=())   # (reason, event kind) that moved
    handoffs: tuple[str, ...] = ()      # hand-off notes: the turn puts its case in the staff queue


class CaseQueueHandoffs:
    """The hand-off until P3's queue and claims (HandoffPort). Safety pages the safety team; an
    AI-owned case becomes ``owner = queue``; the case moves to ``needs_review``, so v1's staff queue
    shows it. Inside a chat turn (``deferring``) the turn's own copy of the case takes the status
    change, so the turn's commit does not overwrite it."""

    def __init__(self, cases: CaseStore, pager: Pager | None = None):
        self.cases = cases
        self.pager = pager or LoggingPager()
        self._deferred: ContextVar[tuple[str, list[str]] | None] = ContextVar("handoffs_deferred", default=None)

    def hand_off(self, key, priority: str, note: str) -> None:
        self.cases.require_case_lock(key.case_id)
        logger.info("handoff workflow=%s priority=%s note=%s", key, priority, note)
        if priority == "SAFETY":
            self.pager.page("safety", key, note)
        workflows = WorkflowStore(self.cases)
        owner = workflows.case_owner(key.case_id)
        if owner is not None and owner[0] == "ai":
            workflows.set_owner(key.case_id, "queue")
        text = f"{priority}: {note}"
        deferred = self._deferred.get()
        if deferred is not None and deferred[0] == key.case_id:
            deferred[1].append(text)
            return
        case = self.cases.get(key.case_id)
        if case is not None:
            to_review(case, self.cases.clock(), text)
            self.cases.commit(case)

    @contextmanager
    def deferring(self, case_id: str) -> Iterator[list[str]]:
        notes: list[str] = []
        token = self._deferred.set((case_id, notes))
        try:
            yield notes
        finally:
            self._deferred.reset(token)


# Rule: a hand-over reopens a resolved case into needs_review (a deliberate choice, recheck 2 F4).
# A hand-over means a person must act now. The case in point is a screening job that could not
# run while staff resolved the case: the message it screens may report a safety problem nobody has
# seen, so the case goes back in front of a person rather than stay resolved. Resolving again is
# one click; a missed safety report is not recoverable.
HAND_OVER_REOPENS_RESOLVED = True


def to_review(case, now, note: str) -> None:
    """Put the case in front of a person (v1's queue) with the hand-off's reason; a resolved case
    is reopened (HAND_OVER_REOPENS_RESOLVED)."""
    from resolvelane.domain.case import CaseStatus

    if note not in case.review_notes:
        case.review_notes.append(note)
    if case.status is CaseStatus.RESOLVED and not HAND_OVER_REOPENS_RESOLVED:
        return
    if case.status is not CaseStatus.NEEDS_REVIEW:
        if case.status is CaseStatus.RESOLVED:
            logger.info("case_reopened_by_hand_over case=%s note=%s", case.case_id, note)
        case.move_to(CaseStatus.NEEDS_REVIEW, now, "assistant", None, f"Hand-off: {note}")


def workflow_orchestrator(cases: CaseStore) -> Orchestrator:
    """The orchestrator as the API and the worker run it in P1: remedies go to the job queue (P2
    replaces the effect stubs) and hand-offs go to the staff queue (P3 replaces it with claims)."""
    return Orchestrator(cases, Ports(JobRemedies(JobStore(cases)), handoffs=CaseQueueHandoffs(cases)))


class WorkflowDesk:
    def __init__(self, orchestrator: Orchestrator, classifier: ReasonClassifier | None = None,
                 agent: WorkflowAgent | None = None):
        self.orchestrator = orchestrator
        self.classifier = classifier or ReasonClassifier()
        self.agent = agent

    @property
    def cases(self):
        return self.orchestrator.cases

    # --- phase 2 ------------------------------------------------------------------------------

    def classify(self, message: str, picked: str | None = None, v1_issues: Sequence[str] = (),
                 history: Sequence[str] = ()) -> Classification:
        """The turn's classification. v1's recognition already ran for this message, so it stands
        in for the model tier (no second call); the keyword rules answer when it found nothing."""
        answer = None if picked else from_v1_issues(v1_issues)
        return self.classifier.classify(message, picked=picked, history=history, model_answer=answer)

    def plan(self, customer_id: str, case_id: str | None, message: str, classification: Classification,
             order_hint: str | None = None, turn_id: str | None = None) -> TurnPlan:
        turn_id = turn_id or uuid.uuid4().hex
        if self.agent is None:
            return TurnPlan(turn_id, classification)
        planned = []
        for reason in classification.reasons:
            workflow = self._current(case_id, reason)
            planned.append(self._run_agent(customer_id, message, workflow, order_hint, turn_id))
        # The case's other live workflows waiting on the customer also see the message: a reply
        # such as "demo-order-2204" answers the question their state asked.
        raised = set(classification.reasons)
        for workflow in self._waiting(case_id):
            if workflow.reason not in raised:
                planned.append(self._run_agent(customer_id, message, workflow, order_hint, turn_id))
        return TurnPlan(turn_id, classification, tuple(planned), agent_ran=True)

    def _waiting(self, case_id: str | None) -> list[Workflow]:
        if case_id is None:
            return []
        return [workflow for workflow in self.orchestrator.workflows.workflows(case_id, live_only=True)
                if self.orchestrator.machine(workflow.reason).tools(workflow.state)]

    def _current(self, case_id: str | None, reason: str) -> Workflow:
        latest = self.orchestrator.workflows.latest_instance(case_id, reason) if case_id else None
        if latest is not None and not latest.terminal:
            return latest
        machine = self.orchestrator.machine(reason)
        now = self.cases.clock()
        return Workflow(case_id=case_id or "", reason=reason, instance=0, state=machine.initial, version=0,
                        release=self.orchestrator.release, terminal=False, order_id=None, context={},
                        created_at=now, updated_at=now)

    def _run_agent(self, customer_id: str, message: str, workflow: Workflow, order_hint: str | None,
                   turn_id: str) -> PlannedWorkflow:
        start, events, results, human = workflow, [], [], False
        for _ in range(MAX_ROUNDS):
            box = ToolBox(self.orchestrator, customer_id, workflow, turn_id)
            view = AgentView(message, workflow.reason, workflow.state, box.allowed,
                             None if workflow.order_id else order_hint, tuple(results))
            calls = self.agent.next_calls(view)
            if isinstance(calls, str) or not calls:
                break                     # words: the reply, never a state change
            for call in calls:
                result = box.call(call if isinstance(call, ToolCall) else ToolCall(str(call)))
                results.append(result)
                if result.event is not None:
                    moved = self.orchestrator.simulate(workflow, result.event)
                    events.append(result.event)
                    if moved is not None:
                        workflow = moved
            human = human or box.human_requested
        return PlannedWorkflow(workflow.reason, start, workflow, tuple(events), tuple(results), human)

    # --- phase 3 ------------------------------------------------------------------------------

    def commit(self, case_id: str, customer_id: str, plan: TurnPlan, order_id: str | None = None) -> TurnOutcome:
        """Inside write(case_key(case_id)), after the case row exists."""
        self.cases.require_case_lock(case_id)
        handoffs = self.orchestrator.ports.handoffs
        if isinstance(handoffs, CaseQueueHandoffs):
            with handoffs.deferring(case_id) as notes:
                outcome = self._commit(case_id, customer_id, plan)
            return TurnOutcome(outcome.workflows, outcome.reply, outcome.applied, tuple(notes))
        return self._commit(case_id, customer_id, plan)

    def _commit(self, case_id: str, customer_id: str, plan: TurnPlan) -> TurnOutcome:
        opened: dict[str, Workflow] = {}
        for reason in plan.reasons:
            workflow, _ = self.orchestrator.open(case_id, reason, order_id=None, actor=customer_id)
            opened[reason] = workflow
        applied, human = [], False
        for item in plan.workflows:
            if item.reason not in opened:     # a live workflow the message did not raise again
                opened[item.reason] = self.orchestrator.workflows.workflow(item.start.key)
            key = opened[item.reason].key
            if item.start.instance not in (0, key.instance):
                continue                   # the planned instance closed meanwhile; its events are stale
            for event in item.events:
                try:
                    results = self.orchestrator.apply(key, event)
                except EventRefused:
                    continue
                if results and results[0].outcome == "moved":
                    applied.append((item.reason, event.kind))
            human = human or item.human_requested
        if human:
            self.request_person(case_id)
        current = tuple(self.orchestrator.workflows.workflow(workflow.key) for workflow in opened.values())
        reply = self._reply(current) if plan.agent_ran and current else None
        return TurnOutcome(current, reply, tuple(applied))

    def _reply(self, workflows: Sequence[Workflow]) -> str | None:
        replies = []
        for workflow in workflows:
            text = self.orchestrator.machine(workflow.reason).replies.get(workflow.state)
            if text and text not in replies:
                replies.append(text)
        return " ".join(replies) or None

    def money_workflow(self, case_id: str) -> str | None:
        """The reason of a live workflow on the case that can compensate the customer, if any."""
        for workflow in self.orchestrator.workflows.workflows(case_id, live_only=True):
            if workflow.reason in MONEY_REASONS:
                return workflow.reason
        return None

    def request_person(self, case_id: str) -> None:
        owner = self.orchestrator.workflows.case_owner(case_id)
        if owner is not None and owner[0] == "ai":
            self.orchestrator.workflows.set_owner(case_id, "queue")
            logger.info("case_owner case=%s owner=queue by=request_for_a_person", case_id)

    def may_reply(self, case_id: str, claim_generation: int | None = None) -> bool:
        """The owner check (Appendix A5): a person who claimed the case speaks, the AI stays silent."""
        owner = self.orchestrator.workflows.case_owner(case_id)
        if owner is None:
            return True
        return owner[0] != "staff" and (claim_generation is None or owner[1] == claim_generation)

    def owner(self, case_id: str) -> tuple[str, int] | None:
        return self.orchestrator.workflows.case_owner(case_id)

    def accept(self, case_id: str, message: str, message_seq: int | None = None,
               picked: str | None = None) -> InputSignal:
        """In the unit of work that stores the message: keyword signals and the screening job."""
        self.cases.require_case_lock(case_id)
        seq = self.orchestrator.workflows.next_input_seq(case_id)
        signals = keyword_signals(message)
        signal = InputSignal(case_id, seq, signals.safety, signals.human)
        self.orchestrator.workflows.insert_signal(signal)
        self.orchestrator.jobs.enqueue(SCREEN_JOB, {"case_id": case_id, "input_seq": seq, "text": message,
                                                    "message_seq": message_seq, "picked": picked},
                                       dedup_key=f"{SCREEN_JOB}:{case_id}:{seq}")
        return signal

    # --- the screen_input job ---------------------------------------------------------------------

    def screen(self, job: Job) -> None:
        payload = job.payload
        case_id, seq = payload["case_id"], int(payload["input_seq"])
        classification = self.classifier.classify(payload["text"], picked=payload.get("picked"))  # no lock held
        with self.cases.write(case_key(case_id)):
            fresh = self.orchestrator.workflows.record_screening(
                case_id, seq, classification.primary, classification.top_two, classification.safety_score,
                self.cases.clock())
            if fresh:
                if classification.signals.human or "human_request" in classification.reasons:
                    self.request_person(case_id)
                for reason in classification.reasons:
                    self.orchestrator.open(case_id, reason)
                logger.info("input_screened case=%s input_seq=%d reasons=%s safety=%s human=%s", case_id, seq,
                            ",".join(classification.reasons) or "other", classification.signals.safety,
                            classification.signals.human)
            self.orchestrator.jobs.finish(job)
