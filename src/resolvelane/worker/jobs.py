"""The worker's jobs: timers, workflow events from the consumer, effects and screening.

``run_jobs`` claims due jobs with ``SKIP LOCKED`` and runs each handler. A handler that changes a
case does its I/O first, with no transaction open, then applies the outcome and marks the job
done in **one** unit of work holding the case lock, so the outcome and the completion commit
together; a retried job finds its event already claimed (``workflow_events``) and does nothing.
A handler that raises is retried with backoff. A job a workflow waits on (its events, timers,
effects, order commands and screening) is never given up: it keeps retrying, backing off up to an
hour, and is reported ``stuck``, because a dead one would leave its workflow waiting forever.
Other jobs, and a cancel poll (the workflow's timer sends the next one), are ``dead`` after 5.
A cancel whose answer is lost (a timeout, a 5xx) is treated as pending and polled by its command
ID; a poll that finds no such command sends the cancel again under the same idempotency key.

A person hears about a workflow job that cannot finish: its case goes to the staff queue once,
when the job becomes ``stuck``, and at once, with the job ``dead``, when the failure is one that
retrying cannot fix (a 4xx answer, a remedy of nothing). The hand-over is a ``hand_over`` job
queued in the failure's own transaction and retried until the case can be had.
"""

from __future__ import annotations

import logging
import uuid

import httpx
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta

from resolvelane import metrics
from resolvelane.domain.workflow import Event, Job, WorkflowKey, event_id_for
from resolvelane.orchestrator.engine import Orchestrator
from resolvelane.orchestrator.ports import RemedyRequest
from resolvelane.orchestrator.rules import RemedyInvalid
from resolvelane.orchestrator.stub_effects import EffectService
from resolvelane.store.cases import case_key
from resolvelane.store.jobs import MAX_ATTEMPTS

logger = logging.getLogger("resolvelane.worker.jobs")

RETRY_PENDING = timedelta(seconds=30)
CANCEL_RESULTS = {"cancelled": "cancel_cancelled", "not_cancelled": "cancel_not_cancelled", "pending": "cancel_pending"}
CHANGE_RESULTS = {"applied": "change_applied", "note_added": "note_added", "refused": "change_refused"}
WORKFLOW_JOBS = frozenset({"workflow_event", "workflow_timer", "remedy_effect", "order_command", "screen_input"})


def _gives_up(job: Job) -> bool:
    """Whether a job may be left dead after MAX_ATTEMPTS. A hand-over never is."""
    if job.kind == "hand_over":
        return False
    return job.kind not in WORKFLOW_JOBS or job.payload.get("operation") == "poll_cancel"


def _permanent(error: Exception) -> bool:
    """A failure that retrying cannot fix: the other service refused the request (4xx, but not a
    timeout or a rate limit), or the rules reached a remedy of nothing."""
    if isinstance(error, RemedyInvalid):
        return True
    return isinstance(error, httpx.HTTPStatusError) and 400 <= error.response.status_code < 500 \
        and error.response.status_code not in (408, 429)


def _answer_lost(error: Exception) -> bool:
    """The request may have reached the order service, but its answer did not reach us."""
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code >= 500
    return isinstance(error, httpx.TransportError)


def _key(payload: dict) -> WorkflowKey:
    return WorkflowKey(payload["case_id"], payload["reason"], int(payload["instance"]))


@dataclass
class JobRunner:
    orchestrator: Orchestrator
    effects: EffectService | None = None
    order_service: object | None = None              # HttpOrderService, or an OrderSim-backed fake
    screen: Callable[[Job], None] | None = None      # the screen_input handler (the classifier's job)
    extra: dict[str, Callable[[Job], None]] = field(default_factory=dict)
    after_each: Callable[[], None] | None = None     # the worker touches its heartbeat here

    @property
    def cases(self):
        return self.orchestrator.cases

    @property
    def jobs(self):
        return self.orchestrator.jobs

    def handlers(self) -> dict[str, Callable[[Job], None]]:
        handlers = {"workflow_event": self.workflow_event, "workflow_timer": self.workflow_timer,
                    "hand_over": self.hand_over}
        if self.effects is not None:
            handlers["remedy_effect"] = self.remedy_effect
        if self.order_service is not None:
            handlers["order_command"] = self.order_command
        if self.screen is not None:
            handlers["screen_input"] = self.screen
        return {**handlers, **self.extra}

    def run_once(self, limit: int = 20) -> int:
        """Sweep due timers, then run up to ``limit`` due jobs. Returns how many ran. Each job is
        claimed just before it runs, so its lease starts then: jobs behind a slow one stay
        ``ready`` for another worker instead of sitting under a lease that runs out."""
        self.orchestrator.sweep_timers(self.cases.clock())
        handlers = self.handlers()
        ran = 0
        for _ in range(limit):
            claimed = self.jobs.claim(self.cases.clock(), kinds=tuple(handlers), limit=1)
            if not claimed:
                break
            ran += 1
            job = claimed[0]
            try:
                handlers[job.kind](job)
                metrics.JOBS.labels(job.kind, "done").inc()
            except Exception as error:
                text = f"{type(error).__name__}: {error}"
                permanent = job.kind in WORKFLOW_JOBS and _permanent(error)
                note = None
                if job.kind in WORKFLOW_JOBS and job.payload.get("case_id"):
                    if permanent:
                        note = f"{job.kind} cannot finish ({text[:200]}); a person must take it over"
                    elif job.attempts >= MAX_ATTEMPTS and not _gives_up(job):
                        # attempts >= 5, not == 5: a lost attempt (a worker that died) skips no hand-over;
                        # the hand-over job's dedup key makes it once.
                        note = f"{job.kind} keeps failing ({text[:200]}); it is retried, but a person should look"
                hand_over = None if note is None else {
                    "case_id": job.payload["case_id"], "reason": job.payload.get("reason"),
                    "instance": job.payload.get("instance"), "note": note, "job_kind": job.kind}
                state = self.jobs.fail(job, text, self.cases.clock(), give_up=_gives_up(job), permanent=permanent,
                                       hand_over=hand_over)
                metrics.JOBS.labels(job.kind, state).inc()
                logger.warning("job_failed kind=%s job=%s attempts=%d state=%s error=%s", job.kind, job.job_id,
                               job.attempts, state, type(error).__name__, exc_info=state in ("dead", "stuck"))
            if self.after_each is not None:
                self.after_each()
        return ran

    def hand_over(self, job: Job) -> None:
        """Put a failed job's case in front of a person (the P1 hand-off: owner and staff queue),
        in one unit of work with this job's completion. Queued with the failure; retried, never
        dead, until the case can be had (a busy case only delays it)."""
        payload = job.payload
        key = WorkflowKey(payload["case_id"], payload.get("reason") or "screening", int(payload.get("instance") or 0))
        machine = self.orchestrator.machines.get(key.reason)
        with self.cases.write(case_key(key.case_id)):
            self.orchestrator.ports.handoffs.hand_off(key, machine.priority if machine else "GENERAL",
                                                      payload["note"])
            self.jobs.finish(job)
        metrics.JOBS.labels(payload.get("job_kind", "unknown"), "handed_over").inc()

    def run_until_idle(self, rounds: int = 50) -> int:
        total = 0
        for _ in range(rounds):
            ran = self.run_once()
            total += ran
            if ran == 0:
                break
        return total

    # --- handlers --------------------------------------------------------------------------------

    def _deliver(self, job: Job, key: WorkflowKey, event: Event) -> None:
        with self.cases.write(case_key(key.case_id)):
            self.orchestrator.apply(key, event)
            self.jobs.finish(job)

    def workflow_event(self, job: Job) -> None:
        payload = job.payload
        self._deliver(job, _key(payload), Event(payload["kind"], payload["source"], uuid.UUID(payload["event_id"]),
                                                dict(payload.get("payload") or {}), actor="system:consumer"))

    def workflow_timer(self, job: Job) -> None:
        key = _key(job.payload)
        with self.cases.write(case_key(key.case_id)):
            self.orchestrator.fire_timer(key, int(job.payload["timer_version"]))
            self.jobs.finish(job)

    def remedy_effect(self, job: Job) -> None:
        """P1 stub of P2's command sender (see stub_effects)."""
        request = RemedyRequest.from_json(job.payload)
        outcome = self.effects.execute(request)  # I/O, no transaction open
        if outcome == "pending":
            self.jobs.retry_later(job, self.cases.clock() + RETRY_PENDING)
            return
        kind = "effect_confirmed" if outcome in ("granted", "succeeded", "applied") else "effect_refused"
        key = WorkflowKey(request.case_id, request.reason, request.instance)
        self._deliver(job, key, Event(kind, "command_result", event_id_for("result", request.request_id, outcome),
                                      {"request_id": request.request_id, "outcome": outcome},
                                      actor="system:worker"))

    def order_command(self, job: Job) -> None:
        payload = job.payload
        key = _key(payload)
        operation, command_id, order_id = payload["operation"], payload["command_id"], payload["order_id"]
        if operation in ("cancel", "poll_cancel"):
            answer = self._cancel(operation, order_id, command_id, payload.get("requested_by", ""))
            if answer["result"] == "not_cancelled" and answer.get("stage") == "cancelled":
                # Not by our command, but the order is cancelled (the platform or merchant got there first).
                answer = {**answer, "result": "cancelled", "cancelled_by": "other"}
            kind = CANCEL_RESULTS[answer["result"]]
        elif operation == "change":
            answer = self.order_service.change(order_id, command_id, payload["change"])
            kind = CHANGE_RESULTS[answer["result"]]
        else:
            raise ValueError(f"unknown order command {operation}")
        self._deliver(job, key, Event(kind, "command_result", event_id_for("result", command_id, answer["result"]),
                                      answer, actor="system:worker"))

    def _cancel(self, operation: str, order_id: str, command_id: str, requested_by: str) -> dict:
        if operation == "poll_cancel":
            answer = self.order_service.command(order_id, command_id)
            if answer is not None:
                return answer
            # The order service never saw the cancel (it was lost on the way): send it again.
        try:
            return self.order_service.cancel(order_id, command_id, requested_by, command_id)
        except Exception as error:
            if not _answer_lost(error):
                raise
            logger.warning("cancel_answer_lost order=%s command=%s error=%s", order_id, command_id,
                           type(error).__name__)
            return {"result": "pending", "command_id": command_id, "answer_lost": True}
