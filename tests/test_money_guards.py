"""Each money guard has a test that fails when the guard is removed (review finding 16).

The reviewer removed each guard below and every P1 test stayed green. Each test here shows the
guard's one job: without it, money moves automatically, or a reply, timer or offset escapes.
"""

import threading
import uuid
from datetime import timedelta

import pytest

from resolvelane.domain.case import MessageRole
from resolvelane.orchestrator import inputs
from resolvelane.store import CaseStore
from resolvelane.store.cases import case_key
from resolvelane.store.jobs import JobStore

from workflow_support import Clock, RecordingRemedies, new_case, open_workflow, orchestrator, project, snapshot

CUSTOMER = "demo-customer-102"
TWO_BURGERS = [{"item_id": "burger", "name": "Burger", "quantity": 2, "unit_price_minor": 650},
               {"item_id": "fries", "name": "Fries", "quantity": 1, "unit_price_minor": 350}]


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(scratch_database, clock):
    return CaseStore(scratch_database, clock=clock)


def claim(orch, store, items, order_id="demo-order-2204", case_id=None):
    """A missing-items claim on the order, through identification and the form. Its final state."""
    workflow = open_workflow(orch, case_id or new_case(store), "missing_items")
    inputs.select_order(orch, CUSTOMER, workflow.key, order_id, action_id=f"pick-{workflow.key}")
    inputs.submit_form(orch, CUSTOMER, workflow.key, uuid.uuid4(), items)
    return orch.workflows.workflow(workflow.key).state


def test_a_claim_without_a_packing_exception_goes_to_a_person(store):
    remedies = RecordingRemedies()
    project(store, snapshot())                                   # no packing exception recorded
    assert claim(orchestrator(store, remedies), store, [("burger", 1)]) == "awaiting_approval"
    assert remedies.requests == []


def test_a_claim_for_an_item_the_packer_did_not_record_goes_to_a_person(store):
    remedies = RecordingRemedies()
    project(store, snapshot(packing_exceptions=[("fries", 1)]))
    assert claim(orchestrator(store, remedies), store, [("burger", 1)]) == "awaiting_approval"
    assert remedies.requests == []


def test_a_claim_after_the_48_hour_window_goes_to_a_person(store, clock):
    remedies = RecordingRemedies()
    project(store, snapshot(packing_exceptions=[("burger", 1)]))   # delivered 40 minutes before T0
    orch = orchestrator(store, remedies)
    clock.advance(hours=47, minutes=30)                          # 48 h 10 min after delivery
    assert claim(orch, store, [("burger", 1)]) == "awaiting_approval"
    assert remedies.requests == []


def test_a_second_automatic_decision_on_the_same_order_goes_to_a_person(store):
    remedies = RecordingRemedies()
    project(store, snapshot(items=TWO_BURGERS, packing_exceptions=[("burger", 2)]))
    orch = orchestrator(store, remedies)
    assert claim(orch, store, [("burger", 1)]) == "remedy_pending"
    assert claim(orch, store, [("burger", 1)]) == "awaiting_approval"   # another case, same order
    assert [r.amount_minor for r in remedies.requests] == [650]


def test_one_automatic_decision_per_order_holds_under_a_race(scratch_database, reopen, clock):
    """[race] Two cases claim the same order at once, in two processes, 200 times: one automatic
    credit each time. Without the order lock both read "no decision yet" and both pay."""
    store = CaseStore(scratch_database, clock=clock)
    other = CaseStore(reopen(scratch_database), clock=clock)
    remedies = RecordingRemedies()
    orchs = (orchestrator(store, remedies), orchestrator(other, remedies))
    for iteration in range(200):
        order_id = f"race-auto-{iteration}"
        project(store, snapshot(order_id=order_id, items=TWO_BURGERS, packing_exceptions=[("burger", 2)],
                                at=clock()))
        keys = []
        for orch in orchs:
            workflow = open_workflow(orch, new_case(store), "missing_items")
            inputs.select_order(orch, CUSTOMER, workflow.key, order_id, action_id=f"pick-{iteration}")
            keys.append(workflow.key)
        before, barrier, errors = len(remedies.requests), threading.Barrier(2), []

        def submit(orch, key):
            try:
                barrier.wait(5)
                inputs.submit_form(orch, CUSTOMER, key, uuid.uuid4(), [("burger", 1)])
            except Exception as error:
                errors.append(error)

        threads = [threading.Thread(target=submit, args=(orch, key)) for orch, key in zip(orchs, keys)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        assert errors == [], (iteration, errors)
        assert len(remedies.requests) == before + 1, iteration
        assert sorted(orchs[0].workflows.workflow(key).state for key in keys) == [
            "awaiting_approval", "remedy_pending"], iteration
        clock.advance(minutes=1)


@pytest.mark.parametrize("band, items, expected", [
    ("high", [("fries", 1)], "awaiting_approval"),       # high risk: never automatic
    ("medium", [("burger", 1)], "awaiting_approval"),    # 650 is over medium's 500
    ("medium", [("fries", 1)], "remedy_pending"),        # 350 is within it
    ("unknown", [("fries", 1)], "awaiting_approval"),    # a band the policy does not name
])
def test_the_risk_band_limits_automatic_decisions(store, band, items, expected):
    remedies = RecordingRemedies()
    project(store, snapshot(packing_exceptions=[("burger", 1), ("fries", 1)]))
    orch = orchestrator(store, remedies, risk_band=lambda customer_id: band)
    assert claim(orch, store, items) == expected
    assert len(remedies.requests) == (1 if expected == "remedy_pending" else 0)


def test_a_policy_limit_for_an_unknown_band_is_not_used(store, monkeypatch):
    """Only low and medium may decide automatically, even if the policy file names another band."""
    from resolvelane.orchestrator import rules

    monkeypatch.setattr(rules, "band_limit", lambda band: 10_000)
    remedies = RecordingRemedies()
    project(store, snapshot(packing_exceptions=[("fries", 1)]))
    orch = orchestrator(store, remedies, risk_band=lambda customer_id: "high")
    assert claim(orch, store, [("fries", 1)]) == "awaiting_approval"


def test_more_of_an_item_than_was_ordered_is_refused(store):
    project(store, snapshot(packing_exceptions=[("burger", 1)]))
    orch = orchestrator(store)
    workflow = open_workflow(orch, new_case(store), "missing_items")
    inputs.select_order(orch, CUSTOMER, workflow.key, "demo-order-2204", action_id="pick")
    for items in ([("burger", 2)], [("burger", 1), ("burger", 1)], [("pizza", 1)], [("burger", 0)]):
        with pytest.raises(inputs.InputRefused):
            inputs.submit_form(orch, CUSTOMER, workflow.key, uuid.uuid4(), items)
    assert orch.workflows.workflow(workflow.key).state == "collect_items"


def test_an_old_timer_does_nothing_when_the_new_one_is_due(store, clock):
    """The old version's job runs after the state was re-entered and the new timer is due: only
    the timer version tells them apart."""
    orch = orchestrator(store)
    recent = [{"stage": "placed", "at": (clock() - timedelta(minutes=20)).isoformat()},
              {"stage": "picked_up", "at": (clock() - timedelta(minutes=5)).isoformat()}]
    project(store, snapshot(stage="picked_up", eta=clock() + timedelta(minutes=40), timeline=recent))
    workflow = open_workflow(orch, new_case(store), "where_is_my_order")
    inputs.select_order(orch, CUSTOMER, workflow.key, "demo-order-2204", action_id="pick")
    old = orch.workflows.workflow(workflow.key).timer_version
    clock.advance(minutes=6)
    assert orch.deliver_timer(workflow.key, old)[0].outcome == "moved"      # re-entered, new timer armed
    reentered = orch.workflows.workflow(workflow.key)
    clock.advance(minutes=6)                                                # the new timer is due too
    assert orch.deliver_timer(workflow.key, old)[0].outcome == "stale_timer"
    assert orch.workflows.workflow(workflow.key).version == reentered.version


def test_a_claim_released_during_the_turn_still_silences_the_turn(scratch_database, clock):
    """A person claims the case and hands it back to the AI while the turn is planned: the owner
    is "ai" again, but the claim generation moved, so the stale turn sends nothing (A5)."""
    from resolvelane.recognition import load_recognizer
    from resolvelane.services.support_chat import handle_message
    from resolvelane.services.workflow_turn import WorkflowDesk, workflow_orchestrator
    from resolvelane.simulator.fixtures import ORDERS
    from resolvelane.simulator.order_source import InMemoryOrderSource

    store = CaseStore(scratch_database, clock=clock)
    desk = WorkflowDesk(workflow_orchestrator(store))
    orders, recognizer = InMemoryOrderSource(ORDERS), load_recognizer()
    first = handle_message(store, orders, recognizer, CUSTOMER, "hello", workflows=desk)

    class ClaimAndRelease:
        def recognize(self, message, history=()):
            with store.write(case_key(first.case_id)):
                desk.orchestrator.workflows.set_owner(first.case_id, "staff", bump_claim=True)
                desk.orchestrator.workflows.set_owner(first.case_id, "ai")
            return recognizer.recognize(message, history)

    turn = handle_message(store, orders, ClaimAndRelease(), CUSTOMER, "anyone there?", first.case_id,
                          workflows=desk)
    assert turn.reply.reply == ""
    assert store.get(first.case_id).messages[-1].role is MessageRole.CUSTOMER


def test_a_job_whose_lease_was_taken_over_cannot_finish(store, clock):
    jobs = JobStore(store)
    jobs.enqueue("noop", {})
    [job] = jobs.claim(clock(), kinds=("noop",), lease_s=30)
    clock.advance(seconds=31)
    [again] = jobs.claim(clock(), kinds=("noop",), lease_s=30)      # another worker takes it over
    with store.write():
        assert jobs.finish(job) is False
    with store.write():
        assert jobs.finish(again) is True


def test_a_reused_form_id_cannot_bring_in_another_claims_form(store, clock):
    """An old form's ID on a new claim: its items (burger) and its time do not count; the new
    submission is refused (finding 13). The same form sent again is still a harmless retry."""
    remedies = RecordingRemedies()
    orch = orchestrator(store, remedies)
    project(store, snapshot(packing_exceptions=[("burger", 1), ("fries", 1)]))
    old = open_workflow(orch, new_case(store), "missing_items")
    inputs.select_order(orch, CUSTOMER, old.key, "demo-order-2204", action_id="pick-old")
    form_id = uuid.uuid4()
    inputs.submit_form(orch, CUSTOMER, old.key, form_id, [("burger", 1)])
    inputs.submit_form(orch, CUSTOMER, old.key, form_id, [("burger", 1)])      # a retry: one form, one credit
    assert len(remedies.requests) == 1
    clock.advance(hours=72)
    new = open_workflow(orch, new_case(store), "missing_items")
    inputs.select_order(orch, CUSTOMER, new.key, "demo-order-2204", action_id="pick-new")
    with pytest.raises(inputs.InputRefused, match="form"):
        inputs.submit_form(orch, CUSTOMER, new.key, form_id, [("fries", 1)])
    with pytest.raises(inputs.InputRefused, match="form"):
        inputs.submit_form(orch, CUSTOMER, old.key, form_id, [("fries", 1)])   # same claim, other items
    assert orch.workflows.workflow(new.key).state == "collect_items"
    assert len(remedies.requests) == 1


@pytest.mark.parametrize("reason", ["missing_items", "wrong_items", "quality_damage"])
def test_an_item_claim_without_items_is_refused(store, reason):
    """Recheck D: these claims are about items; an empty form is refused, not queued at 0."""
    project(store, snapshot(packing_exceptions=[("burger", 1)]))
    orch = orchestrator(store)
    workflow = open_workflow(orch, new_case(store), reason)
    inputs.select_order(orch, CUSTOMER, workflow.key, "demo-order-2204", action_id="pick")
    with pytest.raises(inputs.InputRefused, match="at least one item"):
        inputs.submit_form(orch, CUSTOMER, workflow.key, uuid.uuid4(), [])
    assert orch.workflows.workflow(workflow.key).state == "collect_items"


# --- recheck: three guards the reviewer removed without a test failing ---------------------------

def test_one_void_per_order_holds_under_a_race(scratch_database, reopen, clock):
    """[race] The platform cancels an order two cases are about; both workflows get the event at
    once, in two processes, 100 times: one void each time (the order lock in already_released)."""
    from resolvelane.domain.workflow import Event, event_id_for

    store = CaseStore(scratch_database, clock=clock)
    other = CaseStore(reopen(scratch_database), clock=clock)
    remedies = RecordingRemedies()
    orchs = (orchestrator(store, remedies), orchestrator(other, remedies))
    for iteration in range(100):
        order_id = f"race-void-{iteration}"
        placed = snapshot(order_id=order_id, stage="placed", payment_state="authorized", at=clock(), source_ts=clock())
        project(store, placed)
        keys = []
        for orch in orchs:
            workflow = open_workflow(orch, new_case(store), "cancellation")
            inputs.select_order(orch, CUSTOMER, workflow.key, order_id, action_id=f"pick-{iteration}")
            keys.append(workflow.key)
        project(store, {**placed, "seq": 2, "stage": "cancelled", "cancelled_by": "platform"})
        before, barrier, errors = len(remedies.requests), threading.Barrier(2), []

        def deliver(orch, key):
            try:
                barrier.wait(5)
                orch.deliver(key, Event("cancelled_by_platform", "order_event",
                                        event_id_for("order", order_id, "cancelled_by_platform"),
                                        {"order_id": order_id, "stage": "cancelled",
                                         "payment": {"state": "authorized", "amount_minor": 1000}}))
            except Exception as error:
                errors.append(error)

        threads = [threading.Thread(target=deliver, args=(orch, key)) for orch, key in zip(orchs, keys)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        assert errors == [], (iteration, errors)
        assert [r.rung for r in remedies.requests[before:]] == ["void"], iteration
        clock.advance(minutes=1)


def test_an_approved_v1_refund_also_blocks_the_automatic_credit(store):
    from resolvelane.refunds import RefundProposal
    from resolvelane.services import support_desk
    from resolvelane.services.support_chat import handle_message
    from resolvelane.recognition import load_recognizer
    from resolvelane.simulator.fixtures import ORDERS
    from resolvelane.simulator.order_source import InMemoryOrderSource

    wrap = {"item_id": "item-1", "name": "Vegetable wrap", "quantity": 2, "unit_price_minor": 950}
    project(store, snapshot("demo-order-1001", customer_id="demo-customer-101", items=[wrap],
                            packing_exceptions=[("item-1", 1)]))
    orders = InMemoryOrderSource(ORDERS)
    turn = handle_message(store, orders, load_recognizer(), "demo-customer-101", "One of my wraps is missing.",
                          None, "demo-order-1001")
    refund = support_desk.propose_refund(store, orders, "demo-agent-301", turn.case_id,
                                         RefundProposal((("item-1", 1),), False, "Missing wrap"))
    support_desk.approve_refund(store, orders, "demo-agent-302", refund.refund_id, 1)
    remedies = RecordingRemedies()
    orch = orchestrator(store, remedies)
    workflow = open_workflow(orch, new_case(store, "demo-customer-101"), "missing_items")
    inputs.select_order(orch, "demo-customer-101", workflow.key, "demo-order-1001", action_id="pick")
    inputs.submit_form(orch, "demo-customer-101", workflow.key, uuid.uuid4(), [("item-1", 1)])
    assert orch.workflows.workflow(workflow.key).state == "awaiting_approval"
    assert remedies.requests == []
