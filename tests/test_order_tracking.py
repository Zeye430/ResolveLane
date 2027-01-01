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
