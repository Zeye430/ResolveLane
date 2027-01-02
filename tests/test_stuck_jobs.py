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
