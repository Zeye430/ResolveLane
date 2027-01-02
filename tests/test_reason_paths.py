"""The main paths of each reason's machine, driven by the events that really produce them: the
customer's inputs, tool results, order events, command results and timers (DESIGN §2.2)."""

import uuid
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from resolvelane.domain.workflow import Event, event_id_for
from resolvelane.orchestrator import inputs
from resolvelane.orchestrator.agent import ToolBox, ToolCall
from resolvelane.orchestrator.engine import Orchestrator
from resolvelane.orchestrator.ports import Ports
from resolvelane.orchestrator.stub_effects import InMemoryEffects, JobRemedies
from resolvelane.simulator.order_service import HttpOrderService, OrderSim, create_service
from resolvelane.store import CaseStore
from resolvelane.store.cases import case_key
from resolvelane.store.jobs import JobStore
from resolvelane.worker.jobs import JobRunner

from workflow_support import T0, Clock, new_case, open_workflow, project, snapshot

CUSTOMER = "demo-customer-102"


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(scratch_database, clock):
    return CaseStore(scratch_database, clock=clock)


class Desk:
    def __init__(self, store, sim=None):
        self.store = store
        self.effects = InMemoryEffects()
        self.orch = Orchestrator(store, Ports(JobRemedies(JobStore(store))))
        service = HttpOrderService(client=TestClient(create_service(sim))) if sim is not None else None
        self.runner = JobRunner(self.orch, effects=self.effects, order_service=service)
        self.case_id = new_case(store)

    def open(self, reason, **kwargs):
        return open_workflow(self.orch, self.case_id, reason, **kwargs).key

    def identify(self, key, order_id="demo-order-2204"):
        inputs.select_order(self.orch, CUSTOMER, key, order_id, action_id=str(uuid.uuid4()))
        return self.state(key)

    def form(self, key, items=(("burger", 1),), **kwargs):
        inputs.submit_form(self.orch, CUSTOMER, key, uuid.uuid4(), list(items), **kwargs)
        return self.state(key)

    def press(self, key, action, **payload):
        inputs.press(self.orch, CUSTOMER, key, action, action_id=str(uuid.uuid4()), payload=payload)
        return self.state(key)

    def approve(self, key, approved=True):
        inputs.decide(self.orch, key, "demo-agent-301", approved, decision_id=str(uuid.uuid4()))
        return self.state(key)

    def state(self, key):
        return self.orch.workflows.workflow(key).state

    def states(self):
        return {w.reason: w.state for w in self.orch.workflows.workflows(self.case_id)}


def test_late_within_the_band_is_credited_automatically(store, clock):
    project(store, snapshot(eta=T0 - timedelta(minutes=70)))   # delivered 30 minutes after the ETA
    desk = Desk(store)
    key = desk.open("late")
    assert desk.identify(key) == "credit_offered"
    assert desk.form(key, items=()) == "remedy_pending"
    desk.runner.run_until_idle()
    assert desk.state(key) == "remedy_issued"
    assert [(r.rung, r.amount_minor, r.decided_by) for r in desk.effects.effects()] == [
        ("credit", 500, "system:auto")]


def test_on_time_is_explained_without_a_remedy(store):
    project(store, snapshot(eta=T0 - timedelta(minutes=35)))   # 5 minutes after the ETA
    desk = Desk(store)
    key = desk.open("late")
    assert desk.identify(key) == "explained"
    desk.runner.run_until_idle()
    assert desk.effects.calls == []


def test_late_partial_refund_goes_to_a_person(store):
    project(store, snapshot(eta=T0 - timedelta(minutes=70)))
    desk = Desk(store)
    key = desk.open("late")
    desk.identify(key)
    assert desk.press(key, "partial_refund", amount_minor=400) == "awaiting_approval"
    assert desk.approve(key) == "remedy_pending"
    desk.runner.run_until_idle()
    assert [(r.rung, r.amount_minor) for r in desk.effects.effects()] == [("partial_refund", 400)]


def test_where_is_my_order_shares_the_status_then_offers_late_then_escalates(store, clock):
    recent = [{"stage": "placed", "at": (T0 - timedelta(minutes=30)).isoformat()},
              {"stage": "accepted", "at": (T0 - timedelta(minutes=5)).isoformat()}]
    project(store, snapshot(stage="accepted", eta=T0 + timedelta(minutes=10), timeline=recent))
    desk = Desk(store)
    key = desk.open("where_is_my_order")
    assert desk.identify(key) == "status_shared"
    clock.advance(minutes=30)                                  # 20 minutes past the ETA, no progress
    desk.runner.run_until_idle()
    # Review finding 15: the late workflow it opens knows the order, so the credit is offered now.
    assert desk.states() == {"where_is_my_order": "late_offered", "late": "credit_offered"}
    clock.advance(minutes=45)
    desk.runner.run_until_idle()
    assert desk.state(key) == "stuck"
    # The order arrives after all: the delivered event moves it on.
    project(store, snapshot(seq=2, stage="delivered", at=clock()))
    desk.runner.run_until_idle()
    assert desk.state(key) == "delivered_check"


def test_where_is_my_order_for_a_delivered_order(store):
    project(store, snapshot())
    desk = Desk(store)
    key = desk.open("where_is_my_order")
    assert desk.identify(key) == "delivered_check"


def test_never_arrived_needs_a_person_and_pays_on_approval(store):
    project(store, snapshot())
    desk = Desk(store)
    key = desk.open("never_arrived")
    assert desk.identify(key) == "form_requested"
    assert desk.form(key, items=()) == "awaiting_approval"
    assert desk.approve(key) == "remedy_pending"
    desk.runner.run_until_idle()
    assert desk.state(key) == "remedy_issued"
    assert [(r.rung, r.amount_minor) for r in desk.effects.effects()] == [("full_refund", 1000)]


def test_never_arrived_for_an_order_still_on_its_way_is_where_is_my_order(store):
    project(store, snapshot(stage="picked_up", eta=T0 + timedelta(minutes=10)))
    desk = Desk(store)
    key = desk.open("never_arrived")
    assert desk.identify(key) == "explained"
    assert desk.states()["where_is_my_order"] == "status_shared"  # finding 15: the order is carried over


@pytest.mark.parametrize("reason", ["wrong_items", "quality_damage"])
def test_wrong_and_damaged_items_are_never_automatic(store, reason):
    project(store, snapshot(packing_exceptions=[("burger", 1)]))
    desk = Desk(store)
    key = desk.open(reason)
    assert desk.identify(key) == "collect_items"
    assert desk.form(key) == "awaiting_approval"
    assert desk.approve(key, approved=False) == "explained"
    desk.runner.run_until_idle()
    assert desk.effects.calls == []


def test_an_address_change_before_pickup_is_applied_by_order_sim(store, clock):
    placed = snapshot("demo-order-2205", stage="accepted", eta=T0 + timedelta(minutes=30), at=clock())
    project(store, placed)
    sim = OrderSim([placed], clock=clock)
    desk = Desk(store, sim)
    key = desk.open("order_change")
    assert desk.identify(key, "demo-order-2205") == "awaiting_confirmation"
    assert desk.press(key, "confirm_change", change={"kind": "address", "value": "1 New St"}) == "change_requested"
    desk.runner.run_until_idle()
    assert desk.state(key) == "changed"
    assert [(c["kind"], c["value"]) for c in sim.changes] == [("address", "1 New St")]


def test_an_address_change_after_pickup_is_refused_without_asking_order_sim(store, clock):
    picked = snapshot("demo-order-2205", stage="picked_up", eta=T0 + timedelta(minutes=10), at=clock())
    project(store, picked)
    sim = OrderSim([picked], clock=clock)
    desk = Desk(store, sim)
    key = desk.open("order_change")
    desk.identify(key, "demo-order-2205")
    assert desk.press(key, "confirm_change", change={"kind": "address", "value": "1 New St"}) == "refused"
    desk.runner.run_until_idle()
    assert sim.changes == []


def test_a_courier_note_while_on_the_way(store, clock):
    picked = snapshot("demo-order-2205", stage="picked_up", eta=T0 + timedelta(minutes=10), at=clock())
    project(store, picked)
    desk = Desk(store, OrderSim([picked], clock=clock))
    key = desk.open("order_change")
    desk.identify(key, "demo-order-2205")
    desk.press(key, "confirm_change", change={"kind": "courier_note", "value": "Ring twice"})
    desk.runner.run_until_idle()
    assert desk.state(key) == "courier_note_added"


@pytest.mark.parametrize("category, expected", [("unsafe", "queued"), ("rude", "logged")])
def test_a_courier_report_is_logged_or_handed_to_safety(store, category, expected):
    project(store, snapshot())
    desk = Desk(store)
    key = desk.open("courier_problem")
    assert desk.identify(key) == "report_requested"
    assert desk.form(key, items=(), details={"category": category}) == expected


def test_payment_question_is_answered_from_the_charges_tool(store):
    project(store, snapshot())
    desk = Desk(store)
    key = desk.open("payment_question")
    assert desk.identify(key) == "charges_requested"
    workflow = desk.orch.workflows.workflow(key)
    result = ToolBox(desk.orch, CUSTOMER, workflow, "turn-1").call(ToolCall("get_charges"))
    assert result.ok and result.data["payment"]["amount_minor"] == 1000
    desk.orch.deliver(key, result.event)
    assert desk.state(key) == "explained"
    assert desk.press(key, "dispute") == "queued"


def test_account_questions_and_unauthenticated_contacts(store):
    desk = Desk(store)
    assert desk.state(desk.open("account")) == "faq_answered"
    other = Desk(store)
    assert other.state(other.open("account", context={"unauthenticated": True})) == "queued"


@pytest.mark.parametrize("reason", ["human_request", "allergy_safety"])
def test_people_and_safety_go_straight_to_a_queue(store, reason):
    desk = Desk(store)
    key = desk.open(reason)
    assert desk.state(key) == "queued"
    inputs.staff_close(desk.orch, key, "demo-agent-301", action_id="close-1")
    assert desk.state(key) == "closed"


def test_an_idle_workflow_times_out(store, clock):
    project(store, snapshot())
    desk = Desk(store)
    key = desk.open("missing_items")
    clock.advance(hours=25)
    desk.runner.run_until_idle()
    assert desk.state(key) == "closed"


def test_a_tool_the_state_does_not_offer_is_refused(store):
    project(store, snapshot())
    desk = Desk(store)
    key = desk.open("missing_items")
    box = ToolBox(desk.orch, CUSTOMER, desk.orch.workflows.workflow(key), "turn-1")
    assert box.call(ToolCall("open_claim_form")).error == "not_offered"    # not before the order is known
    assert box.call(ToolCall("get_charges")).error == "not_offered"        # another reason's tool
    assert box.call(ToolCall("select_order", {"order_id": "demo-order-2204"})).event.kind == "order_identified"


def test_an_order_event_moves_the_workflow_of_the_order(store):
    """An order event from the consumer moves the workflow on that order (fan-out and duplicates
    are in test_orchestrator)."""
    project(store, snapshot(stage="picked_up", eta=T0 + timedelta(minutes=10)))
    desk = Desk(store)
    key = desk.open("where_is_my_order")
    desk.identify(key)
    with store.write(case_key(desk.case_id)):
        desk.orch.apply(key, Event("delivered", "order_event", event_id_for("order", "demo-order-2204", "delivered")))
    assert desk.state(key) == "delivered_check"
