"""Cancellation against order-sim's conditional cancel (Appendix A1.2; Appendix D, P1)."""

import re
import threading
import uuid
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from resolvelane.orchestrator import inputs
from resolvelane.orchestrator.ports import Ports
from resolvelane.orchestrator.stub_effects import InMemoryEffects, JobRemedies
from resolvelane.orchestrator.engine import Orchestrator
from resolvelane.simulator.order_service import HttpOrderService, OrderSim, create_service
from resolvelane.store import CaseStore
from resolvelane.store.jobs import JobStore
from resolvelane.worker.jobs import JobRunner

from workflow_support import Clock, new_case, open_workflow, project, snapshot

CUSTOMER = "demo-customer-102"
PROMISES = re.compile(r"(?i)\b(cancelled|refund|void|released|money back)\b")


def setup(store, clock, order_id="demo-order-2205", payment_state="authorized", total=7500):
    placed = snapshot(order_id=order_id, stage="placed", payment_state=payment_state, at=clock(),
                      items=[{"item_id": "curry", "name": "Curry", "quantity": 5, "unit_price_minor": total // 5}],
                      source_ts=clock())
    project(store, placed)  # the projection says placed
    sim = OrderSim([placed], clock=clock)
    effects = InMemoryEffects()
    orch = Orchestrator(store, Ports(JobRemedies(JobStore(store))))
    runner = JobRunner(orch, effects=effects,
                       order_service=HttpOrderService(client=TestClient(create_service(sim))))
    workflow = open_workflow(orch, new_case(store), "cancellation")
    inputs.select_order(orch, CUSTOMER, workflow.key, order_id, action_id=str(uuid.uuid4()))
    assert orch.workflows.workflow(workflow.key).state == "cancel_offered"
    return orch, sim, effects, runner, workflow.key


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(scratch_database, clock):
    return CaseStore(scratch_database, clock=clock)


def test_cancel_before_acceptance_voids_the_hold_at_any_amount(store, clock):
    """Rule 0: a $75 order cancelled while placed, hold not captured: an automatic void."""
    orch, sim, effects, runner, key = setup(store, clock)
    inputs.press(orch, CUSTOMER, key, "cancel", action_id="press-1")
    inputs.press(orch, CUSTOMER, key, "cancel", action_id="press-1")  # a double press is one command
    runner.run_until_idle()
    workflow = orch.workflows.workflow(key)
    assert workflow.state == "remedy_issued"
    assert [(r.rung, r.amount_minor, r.decided_by, r.tier) for r in effects.effects()] == [
        ("void", 7500, "system:auto", "AUTO")]
    assert sim.snapshot("demo-order-2205")["stage"] == "cancelled"
    assert len(sim.commands) == 1


def test_captured_cancel_over_the_band_limit_goes_to_a_person(store, clock):
    orch, sim, effects, runner, key = setup(store, clock, payment_state="captured", total=2000)
    inputs.press(orch, CUSTOMER, key, "cancel", action_id="press-1")
    runner.run_until_idle()
    workflow = orch.workflows.workflow(key)
    assert (workflow.state, workflow.context["proposal"]) == ("awaiting_approval",
                                                              {"rung": "full_refund", "amount_minor": 2000})
    assert effects.effects() == []


def test_captured_cancel_within_the_band_limit_is_refunded_automatically(store, clock):
    orch, sim, effects, runner, key = setup(store, clock, payment_state="captured", total=1200)
    inputs.press(orch, CUSTOMER, key, "cancel", action_id="press-1")
    runner.run_until_idle()
    assert orch.workflows.workflow(key).state == "remedy_issued"
    assert [(r.rung, r.amount_minor, r.tier) for r in effects.effects()] == [("full_refund", 1200, "AUTO")]


RACE_ITERATIONS = 200


def test_cancel_accepted_race(scratch_database, clock):
    """[race] The merchant accepts as the customer presses cancel, 200 times. The projection says
    `placed` throughout; only order-sim's answer counts. Whenever it answers not_cancelled: no void,
    no refund, workflow `explained`. Whenever it cancelled: exactly one void."""
    store = CaseStore(scratch_database, clock=clock)
    answers = []
    for iteration in range(RACE_ITERATIONS):
        order_id = f"race-order-{iteration}"
        orch, sim, effects, runner, key = setup(store, clock, order_id=order_id)
        if iteration == 0:
            sim.advance(order_id, "accepted", publish=False)  # once for certain: accepted first
            inputs.press(orch, CUSTOMER, key, "cancel", action_id="press")
            runner.run_until_idle()
        else:
            barrier, errors = threading.Barrier(2), []

            def accept():
                try:
                    barrier.wait(5)
                    sim.advance(order_id, "accepted", publish=False)
                except Exception as error:
                    errors.append(error)

            def cancel():
                try:
                    barrier.wait(5)
                    inputs.press(orch, CUSTOMER, key, "cancel", action_id="press")
                    runner.run_until_idle()
                except Exception as error:
                    errors.append(error)

            threads = [threading.Thread(target=accept), threading.Thread(target=cancel)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(10)
            assert errors == [], (iteration, errors)
        answer = next(iter(sim.commands.values()))["result"]["result"]
        answers.append(answer)
        workflow = orch.workflows.workflow(key)
        assert orch.workflows.order_status(order_id).stage == "placed", iteration
        if answer == "not_cancelled":
            assert workflow.state == "explained", iteration
            assert effects.calls == [] and "remedy" not in workflow.context, iteration
        else:
            assert workflow.state == "remedy_issued", iteration
            assert [r.rung for r in effects.effects()] == ["void"], iteration
    assert "not_cancelled" in answers


def test_cancel_pending_then_cancelled(store, clock):
    """The merchant takes 4 minutes to decide. The worker polls every 30 s; at minute 4 the cancel
    is confirmed and produces the void. Before that nothing is promised to the customer."""
    orch, sim, effects, runner, key = setup(store, clock)
    sim.cancel_decision_after["demo-order-2205"] = timedelta(minutes=4)
    pressed = clock()
    inputs.press(orch, CUSTOMER, key, "cancel", action_id="press-1")
    runner.run_until_idle()
    assert orch.workflows.workflow(key).state == "cancel_pending"

    states = []
    machine = orch.machine("cancellation")
    while clock() - pressed < timedelta(minutes=6):
        clock.advance(seconds=30)
        runner.run_until_idle()
        workflow = orch.workflows.workflow(key)
        states.append((clock() - pressed, workflow.state))
        if clock() - pressed < timedelta(minutes=4):
            assert workflow.state == "cancel_pending"
            assert effects.calls == []  # no void, no refund
            assert not PROMISES.search(machine.replies[workflow.state]), machine.replies[workflow.state]
    assert dict(states)[timedelta(minutes=4)] == "remedy_issued"
    assert [r.rung for r in effects.effects()] == ["void"]
    polled = [row for row in JobStore(store).jobs("order_command") if row["payload"]["operation"] == "poll_cancel"]
    assert len(polled) == 8  # at 0:30, 1:00, ... 4:00
    assert all(row["state"] == "done" for row in polled)


def test_a_cancel_left_pending_for_ten_minutes_is_handed_off(store, clock):
    """Still unanswered at 10 minutes: a person takes over and the customer is told we are still
    waiting, never that the order could not be cancelled."""
    orch, sim, effects, runner, key = setup(store, clock)
    sim.cancel_decision_after["demo-order-2205"] = timedelta(hours=1)
    inputs.press(orch, CUSTOMER, key, "cancel", action_id="press-1")
    runner.run_until_idle()
    for _ in range(21):
        clock.advance(seconds=30)
        runner.run_until_idle()
    workflow = orch.workflows.workflow(key)
    assert workflow.state == "cancel_timed_out" and workflow.context["handoff"]["priority"] == "MONEY"
    reply = orch.machine("cancellation").replies[workflow.state]
    assert "could not be cancelled" not in reply and not PROMISES.search(reply.replace("cancel your order", ""))
    assert effects.calls == []


def test_a_merchant_who_cancels_after_the_hand_off_still_gets_the_void(store, clock):
    """Review finding 2b: the merchant decides at minute 12. Polling goes on after the hand-off, so
    the late cancel is seen and the hold is voided."""
    orch, sim, effects, runner, key = setup(store, clock)
    sim.cancel_decision_after["demo-order-2205"] = timedelta(minutes=12)
    inputs.press(orch, CUSTOMER, key, "cancel", action_id="press-1")
    runner.run_until_idle()
    for _ in range(40):                                   # 20 minutes
        clock.advance(seconds=30)
        runner.run_until_idle()
    assert orch.workflows.workflow(key).state == "remedy_issued"
    assert [r.rung for r in effects.effects()] == ["void"]


def test_polling_a_cancel_stops_after_a_day(store, clock):
    orch, sim, effects, runner, key = setup(store, clock)
    sim.cancel_decision_after["demo-order-2205"] = timedelta(days=3)
    inputs.press(orch, CUSTOMER, key, "cancel", action_id="press-1")
    runner.run_until_idle()
    for _ in range(26):
        clock.advance(hours=1)
        for _ in range(12):
            clock.advance(minutes=5)
            runner.run_until_idle()
    workflow = orch.workflows.workflow(key)
    assert workflow.state == "cancel_unanswered" and workflow.timer_at is None
    inputs.staff_close(orch, key, "demo-agent-301", action_id="close-1")
    assert orch.workflows.workflow(key).state == "closed"


def test_an_order_cancelled_by_someone_else_is_treated_as_cancelled(store, clock):
    """Review finding 2a: order-sim answers not_cancelled with stage cancelled (the platform got
    there first). That is a cancelled order: the hold is voided, nobody is told it could not be."""
    orch, sim, effects, runner, key = setup(store, clock)
    sim.advance("demo-order-2205", "cancelled", cancelled_by="platform", publish=False)
    inputs.press(orch, CUSTOMER, key, "cancel", action_id="press-1")
    runner.run_until_idle()
    assert orch.workflows.workflow(key).state == "remedy_issued"
    assert [r.rung for r in effects.effects()] == ["void"]


def test_a_platform_cancel_opens_a_cancellation_that_voids_the_hold(store, clock):
    """Review finding 2a: where-is-my-order sees cancelled_by_platform; the cancellation workflow it
    opens starts from that event and voids the hold, without the customer doing anything."""
    placed = snapshot(order_id="demo-order-2205", stage="placed", payment_state="authorized", at=clock(),
                      eta=clock() + timedelta(minutes=40), source_ts=clock(),
                      items=[{"item_id": "curry", "name": "Curry", "quantity": 5, "unit_price_minor": 1500}])
    project(store, placed)
    effects = InMemoryEffects()
    orch = Orchestrator(store, Ports(JobRemedies(JobStore(store))))
    runner = JobRunner(orch, effects=effects)
    wismo = open_workflow(orch, new_case(store), "where_is_my_order")
    inputs.select_order(orch, CUSTOMER, wismo.key, "demo-order-2205", action_id="pick")
    assert orch.workflows.workflow(wismo.key).state == "status_shared"
    timeline = placed["timeline"] + [{"stage": "cancelled", "at": clock().isoformat()}]
    project(store, {**placed, "seq": 2, "stage": "cancelled", "cancelled_by": "platform", "timeline": timeline})
    runner.run_until_idle()
    states = {w.reason: w.state for w in orch.workflows.workflows(wismo.case_id)}
    assert states == {"where_is_my_order": "closed", "cancellation": "remedy_issued"}
    assert [(r.rung, r.amount_minor) for r in effects.effects()] == [("void", 7500)]


def test_one_void_per_order_across_cases(store, clock):
    """A second case about the same cancelled order does not ask for a second void."""
    orch, sim, effects, runner, key = setup(store, clock)
    inputs.press(orch, CUSTOMER, key, "cancel", action_id="press-1")
    runner.run_until_idle()
    assert [r.rung for r in effects.effects()] == ["void"]
    other = open_workflow(orch, new_case(store), "cancellation")
    project(store, {**sim.snapshot("demo-order-2205")})
    inputs.select_order(orch, CUSTOMER, other.key, "demo-order-2205", action_id="pick-2")
    runner.run_until_idle()
    assert orch.workflows.workflow(other.key).state == "already_cancelled"
    assert [r.rung for r in effects.effects()] == ["void"]


# --- review finding 7: a command whose answers are lost does not strand the workflow -------------

class LosesCancelAnswers:
    """order-sim cancels, but every answer to the cancel request itself times out."""

    def __init__(self, service):
        self.service = service

    def cancel(self, *args):
        import httpx

        self.service.cancel(*args)
        raise httpx.ReadTimeout("no answer from the order service")

    def __getattr__(self, name):
        return getattr(self.service, name)


def test_a_cancel_whose_answer_is_lost_is_polled_and_voided(store, clock):
    orch, sim, effects, runner, key = setup(store, clock)
    runner.order_service = LosesCancelAnswers(runner.order_service)
    inputs.press(orch, CUSTOMER, key, "cancel", action_id="press-1")
    for _ in range(10):
        runner.run_until_idle()
        clock.advance(seconds=30)
    runner.run_until_idle()
    assert orch.workflows.workflow(key).state == "remedy_issued"
    assert [r.rung for r in effects.effects()] == ["void"]


def test_workflow_jobs_keep_retrying_instead_of_dying(store, clock):
    """An effect that fails for longer than five attempts is retried, never left dead."""
    orch, sim, effects, runner, key = setup(store, clock)
    real, failures = effects.execute, []

    def flaky(request):
        if len(failures) < 7:
            failures.append(request.request_id)
            raise ConnectionError("wallet unreachable")
        return real(request)

    effects.execute = flaky
    inputs.press(orch, CUSTOMER, key, "cancel", action_id="press-1")
    for _ in range(40):
        runner.run_until_idle()
        clock.advance(minutes=2)
    assert len(failures) == 7
    assert orch.workflows.workflow(key).state == "remedy_issued"
    assert [row["state"] for row in JobStore(store).jobs("remedy_effect")] == ["done"]


def test_a_timer_job_that_keeps_failing_still_fires_later(store, clock, monkeypatch):
    orch, sim, effects, runner, key = setup(store, clock)
    real, failures = orch.fire_timer, []

    def flaky(workflow_key, version):
        if len(failures) < 6:
            failures.append(version)
            raise ConnectionError("database restarting")
        return real(workflow_key, version)

    monkeypatch.setattr(orch, "fire_timer", flaky)
    clock.advance(hours=25)                                    # cancel_offered's 24 h idle timer
    for _ in range(30):
        runner.run_until_idle()
        clock.advance(minutes=2)
    assert orch.workflows.workflow(key).state == "closed"


def test_a_cancel_that_never_reached_the_order_service_is_sent_again(store, clock):
    """The first cancel fails to connect; the poll finds no such command and sends it again."""
    orch, sim, effects, runner, key = setup(store, clock)
    service, calls = runner.order_service, []

    class Unreachable:
        def cancel(self, *args):
            import httpx

            calls.append(args)
            if len(calls) == 1:
                raise httpx.ConnectError("connection refused")
            return service.cancel(*args)

        def __getattr__(self, name):
            return getattr(service, name)

    runner.order_service = Unreachable()
    inputs.press(orch, CUSTOMER, key, "cancel", action_id="press-1")
    for _ in range(5):
        runner.run_until_idle()
        clock.advance(seconds=30)
    assert len(calls) == 2 and calls[0] == calls[1]               # the same command ID both times
    assert orch.workflows.workflow(key).state == "remedy_issued"
    assert len(sim.commands) == 1


def test_only_jobs_nothing_waits_on_are_left_dead(store, clock):
    jobs = JobStore(store)
    jobs.enqueue("v1_other", {}, dedup_key="a")
    jobs.enqueue("workflow_timer", {}, dedup_key="b")
    states = {}
    for _ in range(7):
        for job in jobs.claim(clock(), limit=10):
            states[job.kind] = jobs.fail(job, "boom", clock(), give_up=job.kind != "workflow_timer")
        clock.advance(minutes=3)
    assert states == {"v1_other": "dead", "workflow_timer": "stuck"}
    assert [row["state"] for row in jobs.jobs("workflow_timer")] == ["ready"]


def test_one_action_id_for_two_different_buttons_is_refused(store, clock):
    """Nit 20: the second button is refused (409), not silently taken for a retry of the first."""
    orch, sim, effects, runner, key = setup(store, clock)
    inputs.press(orch, CUSTOMER, key, "cancel", action_id="press-1")
    inputs.press(orch, CUSTOMER, key, "cancel", action_id="press-1")           # a retry is fine
    with pytest.raises(inputs.InputRefused, match="action ID"):
        inputs.press(orch, CUSTOMER, key, "done", action_id="press-1")


def test_a_slow_job_does_not_let_another_worker_repeat_the_jobs_after_it(store, clock):
    """Nit 17: each job's lease starts when it is taken, so jobs waiting behind slow ones are not
    claimed under a lease that runs out before they start, and another worker does not repeat them."""
    orch = Orchestrator(store, Ports(JobRemedies(JobStore(store))))
    runs = []

    def quick(job):                                            # the other worker's jobs take no time
        runs.append(job.payload["n"])
        JobStore(store).finish(job)

    other = JobRunner(orch, extra={"probe": quick})

    def slow(job):
        runs.append(job.payload["n"])
        clock.advance(seconds=20)                              # each job takes 20 s, inside a 30 s lease
        if len(runs) == 2:
            other.run_once()                                   # another worker looks, 40 s after the first claim
        JobStore(store).finish(job)

    first = JobRunner(orch, extra={"probe": slow})
    for n in range(3):
        JobStore(store).enqueue("probe", {"n": n}, dedup_key=f"probe-{n}")
    first.run_once()
    assert sorted(runs) == [0, 1, 2]


# --- recheck A and C: nothing left to release is already cancelled ---------------------------------

def cancelled_order(store, clock, payment_state, total=1500, order_id="demo-order-2206"):
    items = [{"item_id": "curry", "name": "Curry", "quantity": 1, "unit_price_minor": total}]
    project(store, snapshot(order_id=order_id, stage="cancelled", payment_state=payment_state, at=clock(),
                            items=items, source_ts=clock()))
    return order_id


@pytest.mark.parametrize("payment_state", ["refunded", "voided"])
def test_an_order_whose_payment_was_already_released_is_already_cancelled(store, clock, payment_state):
    """Recheck A: never a second full refund for an order already refunded or voided."""
    order_id = cancelled_order(store, clock, payment_state)
    effects = InMemoryEffects()
    orch = Orchestrator(store, Ports(JobRemedies(JobStore(store))))
    workflow = open_workflow(orch, new_case(store), "cancellation")
    inputs.select_order(orch, CUSTOMER, workflow.key, order_id, action_id="pick")
    JobRunner(orch, effects=effects).run_until_idle()
    workflow = orch.workflows.workflow(workflow.key)
    assert workflow.state == "already_cancelled" and "proposal" not in workflow.context
    assert effects.effects() == [] and orch.blockers(workflow.case_id) == []


def test_the_refunded_demo_order_in_chat_is_already_cancelled(store):
    """The reviewer's scenario: demo-order-1004 (cancelled, refunded), scripted agent."""
    from resolvelane.services.support_chat import handle_message
    from resolvelane.services.workflow_turn import WorkflowDesk, workflow_orchestrator
    from resolvelane.orchestrator.agent import ScriptedAgent
    from resolvelane.recognition import load_recognizer
    from resolvelane.simulator.fixtures import ORDERS
    from resolvelane.simulator.order_service import v1_snapshot
    from resolvelane.simulator.order_source import InMemoryOrderSource

    order = next(order for order in ORDERS if order.order_id == "demo-order-1004")
    project(store, v1_snapshot(order))
    desk = WorkflowDesk(workflow_orchestrator(store), agent=ScriptedAgent())
    turn = handle_message(store, InMemoryOrderSource(ORDERS), load_recognizer(), order.customer_id,
                          "Why was my order demo-order-1004 cancelled?", workflows=desk)
    workflow = {w.reason: w for w in desk.orchestrator.workflows.workflows(turn.case_id)}["cancellation"]
    assert workflow.state == "already_cancelled"
    assert "proposal" not in workflow.context


def test_a_cancelled_order_worth_nothing_is_already_cancelled(store, clock):
    """Recheck C, chat side: choosing such an order no longer fails."""
    order_id = cancelled_order(store, clock, "authorized", total=0)
    orch = Orchestrator(store, Ports(JobRemedies(JobStore(store))))
    workflow = open_workflow(orch, new_case(store), "cancellation")
    inputs.select_order(orch, CUSTOMER, workflow.key, order_id, action_id="pick")
    assert orch.workflows.workflow(workflow.key).state == "already_cancelled"


def test_cancelling_an_order_worth_nothing_finishes_its_command(store, clock):
    """Recheck C, worker side: the command job finishes instead of failing for ever."""
    orch, sim, effects, runner, key = setup(store, clock, total=0)
    inputs.press(orch, CUSTOMER, key, "cancel", action_id="press-1")
    runner.run_until_idle()
    assert orch.workflows.workflow(key).state == "already_cancelled"
    assert [row["state"] for row in JobStore(store).jobs("order_command")] == ["done"]
    assert effects.effects() == []


def test_a_cancel_answer_without_a_payment_goes_to_a_person(store, clock):
    """Recheck 2, F2: no payment block means the amount is unknown, not 0: a person decides,
    instead of closing the cancellation as already_cancelled with nothing released."""
    orch, sim, effects, runner, key = setup(store, clock)
    service = runner.order_service

    class NoPayment:
        def cancel(self, *args):
            answer = service.cancel(*args)
            return {name: value for name, value in answer.items() if name != "payment"}

        def __getattr__(self, name):
            return getattr(service, name)

    runner.order_service = NoPayment()
    inputs.press(orch, CUSTOMER, key, "cancel", action_id="press-1")
    runner.run_until_idle()
    workflow = orch.workflows.workflow(key)
    assert workflow.state == "awaiting_approval"
    assert effects.effects() == []
    transitions = [row["event"] for row in orch.workflows.transitions(key)]
    assert transitions[-1] == "evaluated"
    assert workflow.context.get("payment_unknown") is True
