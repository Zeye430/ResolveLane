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
    orch, sim, effects, runner, key = setup(store, clock)
    sim.cancel_decision_after["demo-order-2205"] = timedelta(hours=1)
    inputs.press(orch, CUSTOMER, key, "cancel", action_id="press-1")
    runner.run_until_idle()
    for _ in range(21):
        clock.advance(seconds=30)
        runner.run_until_idle()
    workflow = orch.workflows.workflow(key)
    assert workflow.state == "explained" and workflow.context["handoff"]["priority"] == "MONEY"
    assert effects.calls == []
