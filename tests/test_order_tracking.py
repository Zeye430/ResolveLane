"""where_is_my_order against the order-status projection: an event that lands while the order
is being picked (review finding 8) and a progress check that has to end (finding 9)."""

import threading
from datetime import timedelta

import pytest

from resolvelane.orchestrator import inputs
from resolvelane.store import CaseStore
from resolvelane.worker.jobs import JobRunner

from workflow_support import Clock, new_case, open_workflow, orchestrator, project, snapshot

CUSTOMER = "demo-customer-102"


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(scratch_database, clock):
    return CaseStore(scratch_database, clock=clock)


def on_the_way(clock, seq=1):
    recent = [{"stage": "placed", "at": (clock() - timedelta(minutes=20)).isoformat()},
              {"stage": "picked_up", "at": (clock() - timedelta(minutes=5)).isoformat()}]
    return snapshot(seq=seq, stage="picked_up", eta=clock() + timedelta(minutes=40), timeline=recent,
                    source_ts=clock())


def test_delivered_while_the_order_is_being_picked_still_reaches_the_workflow(store, clock):
    orch = orchestrator(store)
    project(store, on_the_way(clock))
    workflow = open_workflow(orch, new_case(store), "where_is_my_order")
    delivered = snapshot(seq=2, stage="delivered", source_ts=clock())
    real_apply, consumer = orch.apply, []

    def apply_then_project(key, event):
        results = real_apply(key, event)
        if event.kind == "order_identified":
            # The consumer projects `delivered` before the turn commits.
            thread = threading.Thread(target=lambda: consumer.append(project(store, delivered)))
            thread.start()
            thread.join(timeout=1.0)
            consumer.append(thread)
        return results

    orch.apply = apply_then_project
    inputs.select_order(orch, CUSTOMER, workflow.key, "demo-order-2204", action_id="pick")
    orch.apply = real_apply
    consumer[-1].join(timeout=10)
    JobRunner(orch).run_until_idle()
    assert orch.workflows.workflow(workflow.key).state == "delivered_check"


def tracking(orch, store, clock):
    project(store, on_the_way(clock))
    workflow = open_workflow(orch, new_case(store), "where_is_my_order")
    inputs.select_order(orch, CUSTOMER, workflow.key, "demo-order-2204", action_id="pick")
    assert orch.workflows.workflow(workflow.key).state == "status_shared"
    return workflow.key


def check(orch, key):
    return orch.deliver_timer(key, orch.workflows.workflow(key).timer_version)


def test_a_customer_cancelled_order_ends_the_progress_checks(store, clock):
    """A customer cancel emits no order event: the next progress check sees it and closes."""
    orch = orchestrator(store)
    key = tracking(orch, store, clock)
    project(store, snapshot(seq=2, stage="cancelled", source_ts=clock()))
    clock.advance(minutes=6)
    check(orch, key)
    assert orch.workflows.workflow(key).state == "closed"


def test_a_delivery_the_workflow_missed_is_seen_by_the_progress_check(store, clock):
    orch = orchestrator(store)
    key = tracking(orch, store, clock)
    project(store, snapshot(seq=2, stage="delivered", source_ts=clock()))   # its event job never runs
    clock.advance(minutes=6)
    check(orch, key)
    assert orch.workflows.workflow(key).state == "delivered_check"


def test_progress_checks_stop_after_six_hours(store, clock):
    """The order keeps moving (so it is never stuck) but never arrives: tracking ends."""
    orch = orchestrator(store)
    key = tracking(orch, store, clock)
    checks = 0
    while not orch.workflows.workflow(key).terminal and checks < 200:
        clock.advance(minutes=6)
        project(store, {**on_the_way(clock, seq=checks + 2)})             # a fresh timeline and ETA each time
        check(orch, key)
        checks += 1
    assert orch.workflows.workflow(key).state == "closed"
    assert checks <= 61


@pytest.mark.parametrize("cancelled_by", ["platform", "merchant"])
def test_a_progress_check_that_sees_a_platform_cancel_opens_the_cancellation(store, clock, cancelled_by):
    """Recheck B: the check runs after the cancel is projected but before its event's job: the
    cancellation still opens and the hold is voided."""
    from resolvelane.orchestrator.engine import Orchestrator
    from resolvelane.orchestrator.ports import Ports
    from resolvelane.orchestrator.stub_effects import InMemoryEffects, JobRemedies
    from resolvelane.store.jobs import JobStore

    orch = Orchestrator(store, Ports(JobRemedies(JobStore(store))))
    key = tracking(orch, store, clock)
    cancelled = {**snapshot(seq=2, stage="cancelled", payment_state="authorized", source_ts=clock()),
                 "cancelled_by": cancelled_by}
    project(store, cancelled)                                  # its cancelled_by_platform job waits
    clock.advance(minutes=6)
    check(orch, key)
    effects = InMemoryEffects()
    JobRunner(orch, effects=effects).run_until_idle()
    states = {w.reason: w.state for w in orch.workflows.workflows(key.case_id)}
    assert states == {"where_is_my_order": "closed", "cancellation": "remedy_issued"}
    assert [r.rung for r in effects.effects()] == ["void"]
