"""A job that cannot finish reaches a person (recheck decision 2).

A job a workflow waits on never goes dead by itself (review finding 7), so one that keeps failing
is put in front of a person: once, when it becomes ``stuck``. A failure that retrying cannot fix
(a 4xx answer, a remedy of nothing) hands the case to a person at once instead of retrying.
"""

import uuid
from datetime import timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

from resolvelane.domain.case import CaseStatus
from resolvelane.orchestrator import inputs, rules
from resolvelane.orchestrator.stub_effects import InMemoryEffects
from resolvelane.services.workflow_turn import workflow_orchestrator
from resolvelane.simulator.order_service import HttpOrderService, OrderSim, create_service
from resolvelane.store import CaseStore
from resolvelane.store.jobs import MAX_ATTEMPTS, JobStore
from resolvelane.worker.jobs import JobRunner

from workflow_support import Clock, new_case, open_workflow, project, snapshot

CUSTOMER = "demo-customer-102"


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(scratch_database, clock):
    return CaseStore(scratch_database, clock=clock)


def status_error(code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://payment-sim/wallet/credits")
    return httpx.HTTPStatusError(f"{code}", request=request, response=httpx.Response(code, request=request))


def cancel_setup(store, clock, total=7500):
    placed = snapshot(order_id="demo-order-2205", stage="placed", payment_state="authorized", at=clock(),
                      items=[{"item_id": "curry", "name": "Curry", "quantity": 1, "unit_price_minor": total}],
                      source_ts=clock())
    project(store, placed)
    sim = OrderSim([placed], clock=clock)
    orch = workflow_orchestrator(store)                 # hand-offs go to the staff queue
    effects = InMemoryEffects()
    runner = JobRunner(orch, effects=effects, order_service=HttpOrderService(client=TestClient(create_service(sim))))
    key = open_workflow(orch, new_case(store), "cancellation").key
    inputs.select_order(orch, CUSTOMER, key, "demo-order-2205", action_id="pick")
    inputs.press(orch, CUSTOMER, key, "cancel", action_id="press")
    return orch, effects, runner, key


def run_for(runner, clock, minutes, step_s=60):
    for _ in range(int(minutes * 60 / step_s)):
        runner.run_until_idle()
        clock.advance(seconds=step_s)


def test_a_job_that_becomes_stuck_puts_its_case_in_the_staff_queue_once(store, clock):
    orch, effects, runner, key = cancel_setup(store, clock)
    effects.execute = lambda request: (_ for _ in ()).throw(ConnectionError("wallet unreachable"))
    run_for(runner, clock, minutes=6 * 60, step_s=120)
    [job] = JobStore(store).jobs("remedy_effect")
    assert job["state"] == "ready" and job["attempts"] > MAX_ATTEMPTS + 1
    case = store.get(key.case_id)
    assert case.status is CaseStatus.NEEDS_REVIEW
    stuck = [note for note in case.review_notes if "remedy_effect" in note]
    assert len(stuck) == 1 and "ConnectionError" in stuck[0]
    assert orch.workflows.case_owner(key.case_id)[0] == "queue"


@pytest.mark.parametrize("code", [404, 409, 422])
def test_a_4xx_answer_hands_the_case_to_a_person_instead_of_retrying(store, clock, code):
    orch, effects, runner, key = cancel_setup(store, clock)
    calls = []

    def refuses(request):
        calls.append(request)
        raise status_error(code)

    effects.execute = refuses
    run_for(runner, clock, minutes=30)
    assert len(calls) == 1
    [job] = JobStore(store).jobs("remedy_effect")
    assert job["state"] == "dead"
    case = store.get(key.case_id)
    assert case.status is CaseStatus.NEEDS_REVIEW
    assert any("remedy_effect" in note and str(code) in note for note in case.review_notes)


def test_a_remedy_of_nothing_in_a_job_hands_the_case_to_a_person(store, clock, monkeypatch):
    """The reviewer's C on the worker: a cancel of an order worth 0 with the guard gone."""
    monkeypatch.setitem(rules.GUARDS, "nothing_to_release", lambda step: False)
    orch, effects, runner, key = cancel_setup(store, clock, total=0)
    run_for(runner, clock, minutes=30)
    [job] = JobStore(store).jobs("order_command")
    assert (job["state"], job["attempts"]) == ("dead", 1)
    case = store.get(key.case_id)
    assert case.status is CaseStatus.NEEDS_REVIEW
    assert any("RemedyInvalid" in note for note in case.review_notes)


def test_a_stuck_job_backs_off_beyond_two_minutes_up_to_an_hour(store, clock):
    jobs = JobStore(store)
    jobs.enqueue("workflow_timer", {}, dedup_key="t")
    delays = []
    for _ in range(10):
        [job] = jobs.claim(clock(), limit=1)
        jobs.fail(job, "boom", clock(), give_up=False)
        [row] = jobs.jobs("workflow_timer")
        delay = (row["ready_at"] - clock()).total_seconds()
        delays.append(int(delay))
        clock.advance(seconds=delay)
    assert delays == [2, 8, 30, 120, 240, 480, 960, 1920, 3600, 3600]


def test_the_runner_beats_after_every_job(store, clock):
    """A pass of slow or failing jobs does not starve the worker's heartbeat (health check 30 s)."""
    beats, ran = [], []

    def probe(job):
        ran.append(job.payload["n"])
        if job.payload["n"] == 1:
            raise ConnectionError("down")
        JobStore(store).finish(job)

    runner = JobRunner(workflow_orchestrator(store), extra={"probe": probe}, after_each=lambda: beats.append(len(ran)))
    for n in range(3):
        JobStore(store).enqueue("probe", {"n": n}, dedup_key=f"probe-{n}")
    runner.run_once()
    assert beats == [1, 2, 3]


# --- recheck 2, F1: a hand-over is never lost ------------------------------------------------------

def hold_case_lock(store, case_id):
    """Another request holding the case (a busy case): returns the release."""
    import threading

    from resolvelane.store.cases import case_key

    held, release = threading.Event(), threading.Event()

    def hold():
        with store.write(case_key(case_id)):
            held.set()
            release.wait(30)

    thread = threading.Thread(target=hold)
    thread.start()
    held.wait(10)

    def done():
        release.set()
        thread.join(10)
    return done


def test_a_permanent_failure_is_handed_over_even_when_the_case_is_busy(store, clock, scratch_database):
    orch, effects, runner, key = cancel_setup(store, clock)
    effects.execute = lambda request: (_ for _ in ()).throw(status_error(409))
    runner.run_once(limit=1)                                 # the cancel: the void's effect job is queued
    assert [row["state"] for row in JobStore(store).jobs("remedy_effect")] == ["ready"]
    scratch_database.lock_timeout_s = 0.3
    release = hold_case_lock(store, key.case_id)
    try:
        runner.run_until_idle()                              # the effect fails; the case is locked
    finally:
        release()
    assert store.get(key.case_id).status is not CaseStatus.NEEDS_REVIEW
    run_for(runner, clock, minutes=10)                       # the hand-over is retried
    case = store.get(key.case_id)
    assert case.status is CaseStatus.NEEDS_REVIEW
    assert sum("remedy_effect" in note for note in case.review_notes) == 1
    assert [row["state"] for row in JobStore(store).jobs("remedy_effect")] == ["dead"]


def test_a_stuck_job_is_handed_over_even_if_its_fifth_attempt_was_lost(store, clock):
    """The worker died during attempt 5 (its lease ran out), so the job fails at 4 and then 6."""
    orch, effects, runner, key = cancel_setup(store, clock)
    effects.execute = lambda request: (_ for _ in ()).throw(ConnectionError("wallet unreachable"))
    jobs = JobStore(store)
    for _ in range(4):
        runner.run_until_idle()
        clock.advance(minutes=3)
    [job] = jobs.claim(clock(), kinds=("remedy_effect",), limit=1)   # attempt 5, then the worker dies
    assert job.attempts == MAX_ATTEMPTS
    clock.advance(minutes=1)
    run_for(runner, clock, minutes=20)
    case = store.get(key.case_id)
    assert case.status is CaseStatus.NEEDS_REVIEW
    assert sum("remedy_effect" in note for note in case.review_notes) == 1


def test_a_hand_over_waits_out_a_case_busy_for_hours(store, clock, scratch_database):
    """The hand-over job itself is never dead: it waits for the case however often it is busy."""
    orch, effects, runner, key = cancel_setup(store, clock)
    effects.execute = lambda request: (_ for _ in ()).throw(status_error(409))
    runner.run_once(limit=1)
    scratch_database.lock_timeout_s = 0.2
    release = hold_case_lock(store, key.case_id)
    try:
        for _ in range(MAX_ATTEMPTS + 2):
            runner.run_until_idle()
            clock.advance(hours=1, minutes=1)
        [hand_over] = [row for row in JobStore(store).jobs("hand_over") if row["payload"]["job_kind"] == "remedy_effect"]
        assert hand_over["state"] == "ready" and hand_over["attempts"] > MAX_ATTEMPTS
    finally:
        release()
    run_for(runner, clock, minutes=70, step_s=600)
    assert store.get(key.case_id).status is CaseStatus.NEEDS_REVIEW


# --- recheck 2, F4: the rule that a hand-over reopens a resolved case ------------------------------

def test_a_stuck_screening_reopens_a_resolved_case_for_a_person(store, clock):
    """The screening of a message could not run, and staff resolved the case meanwhile. The
    message may report a safety problem nobody has seen, so the hand-over reopens the case into
    needs_review (workflow_turn.HAND_OVER_REOPENS_RESOLVED) instead of leaving it resolved."""
    from resolvelane.services import support_desk
    from resolvelane.services.workflow_turn import WorkflowDesk
    from resolvelane.services.support_chat import handle_message
    from resolvelane.recognition import load_recognizer
    from resolvelane.simulator.fixtures import ORDERS
    from resolvelane.simulator.order_source import InMemoryOrderSource

    orch = workflow_orchestrator(store)
    desk = WorkflowDesk(orch)
    turn = handle_message(store, InMemoryOrderSource(ORDERS), load_recognizer(), CUSTOMER,
                          "what are your opening hours", workflows=desk)
    support_desk.resolve(store, "demo-agent-301", turn.case_id, "answered", close_workflows=orch.close_case)
    assert store.get(turn.case_id).status is CaseStatus.RESOLVED

    def screening_down(job):
        raise ConnectionError("classifier unreachable")

    runner = JobRunner(orch, screen=screening_down)
    run_for(runner, clock, minutes=12 * 60, step_s=600)
    case = store.get(turn.case_id)
    assert case.status is CaseStatus.NEEDS_REVIEW
    assert case.transitions[-1].from_status is CaseStatus.RESOLVED
    assert any("screen_input keeps failing" in note for note in case.review_notes)
