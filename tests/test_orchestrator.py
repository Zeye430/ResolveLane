"""The orchestrator's transitions, events and timers (Appendix A9; Appendix D, P1)."""

import threading
import uuid
from datetime import timedelta

import pytest

from resolvelane.domain.workflow import Event, WorkflowKey, event_id_for
from resolvelane.orchestrator import inputs
from resolvelane.orchestrator.rules import RemedyInvalid
from resolvelane.orchestrator.engine import CaseHasOpenCommand, EventRefused
from resolvelane.store import CaseStore
from resolvelane.store.cases import case_key
from resolvelane.store.jobs import JobStore

from workflow_support import Clock, RecordingRemedies, new_case, open_workflow, orchestrator, project, snapshot

CUSTOMER = "demo-customer-102"


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(scratch_database, clock):
    return CaseStore(scratch_database, clock=clock)


def identified(orch, case_id, reason, order_id="demo-order-2204"):
    workflow = open_workflow(orch, case_id, reason)
    inputs.select_order(orch, CUSTOMER, workflow.key, order_id, action_id=f"pick-{reason}")
    return orch.workflows.workflow(workflow.key)


def test_a_workflow_moves_only_on_its_events(store):
    orch = orchestrator(store)
    project(store, snapshot())
    case_id = new_case(store)
    workflow = open_workflow(orch, case_id, "missing_items")
    assert (workflow.state, workflow.version, workflow.timer_event) == ("identify_order", 0, "idle_timeout")

    inputs.select_order(orch, CUSTOMER, workflow.key, "demo-order-2204", action_id="pick-1")
    moved = orch.workflows.workflow(workflow.key)
    assert (moved.state, moved.version, moved.order_id, moved.timer_event) == ("collect_items", 1, "demo-order-2204",
                                                                              "form_timeout")
    assert moved.timer_at == store.clock() + timedelta(hours=24)
    assert [(t["from_state"], t["to_state"], t["event"]) for t in orch.workflows.transitions(workflow.key)] == [
        ("identify_order", "collect_items", "order_identified")]


def test_an_event_from_the_model_is_refused(store):
    """No model output moves the state: an event claimed from a source the catalogue does not list."""
    orch = orchestrator(store)
    case_id = new_case(store)
    workflow = open_workflow(orch, case_id, "missing_items")
    for source in ("model", "tool_result_text", "order_event", "form"):
        with pytest.raises(EventRefused):
            orch.deliver(workflow.key, Event("order_identified", source, payload={"order_id": "demo-order-2204"}))
    with pytest.raises(EventRefused):
        orch.deliver(workflow.key, Event("the_order_is_identified", "tool_result"))
    assert orch.workflows.workflow(workflow.key).state == "identify_order"
    assert orch.workflows.applied_events(workflow.key) == []


def test_another_customers_order_is_not_identified(store):
    orch = orchestrator(store)
    project(store, snapshot(customer_id="demo-customer-103"))
    workflow = open_workflow(orch, new_case(store), "missing_items")
    with pytest.raises(inputs.NotFound):
        inputs.select_order(orch, CUSTOMER, workflow.key, "demo-order-2204", action_id="pick-1")
    assert orch.workflows.workflow(workflow.key).state == "identify_order"


def test_workflow_writes_need_the_case_lock(store):
    orch = orchestrator(store)
    workflow = open_workflow(orch, new_case(store), "missing_items")
    with pytest.raises(RuntimeError, match="needs write"):
        orch.apply(workflow.key, Event("customer_done", "customer_action"))
    with pytest.raises(RuntimeError, match="needs write"):
        orch.open(workflow.case_id, "late")


def test_an_unmatched_event_is_recorded_as_ignored_and_changes_nothing(store):
    orch = orchestrator(store)
    workflow = open_workflow(orch, new_case(store), "missing_items")
    event = Event("customer_done", "customer_action")
    assert orch.deliver(workflow.key, event)[0].outcome == "ignored"
    assert orch.workflows.workflow(workflow.key).version == 0
    assert [row["kind"] for row in orch.workflows.ignored_events(workflow.key)] == ["customer_done"]


def test_nothing_leaves_a_terminal_state_and_a_follow_up_opens_a_new_instance(store, clock):
    orch = orchestrator(store)
    project(store, snapshot())
    case_id = new_case(store)
    workflow = identified(orch, case_id, "missing_items")
    clock.advance(hours=25)
    key = workflow.key
    orch.sweep_timers(clock())
    job = JobStore(store).jobs("workflow_timer")[-1]["payload"]
    assert orch.deliver_timer(key, job["timer_version"])[0].to_state == "closed"
    assert orch.deliver(key, Event("order_identified", "customer_action", payload={"order_id": "x"}))[0].outcome \
        == "terminal"

    again = open_workflow(orch, case_id, "missing_items")
    assert (again.instance, again.follows_instance, again.state) == (2, 1, "identify_order")
    assert open_workflow(orch, case_id, "missing_items").instance == 2  # idempotent while live


def test_duplicate_fanout_event(store):
    """One source event reaches two workflows: each applies it once; a redelivery changes nothing."""
    orch = orchestrator(store)
    project(store, snapshot(stage="picked_up", seq=3))
    first, second = new_case(store), new_case(store)
    workflows = [identified(orch, first, "where_is_my_order"), identified(orch, second, "where_is_my_order"),
                 identified(orch, second, "cancellation")]
    assert [w.state for w in workflows] == ["status_shared", "status_shared", "cancel_offered"]
    delivered = event_id_for("order", "demo-order-2204", 4, "delivered")

    for _ in range(3):  # the consumer's job retried, and the event replayed from the topic
        outcomes = [orch.deliver(w.key, Event("delivered", "order_event", delivered, {"seq": 4}))[0].outcome
                    for w in workflows]
    assert outcomes == ["duplicate", "duplicate", "duplicate"]
    states = [orch.workflows.workflow(w.key).state for w in workflows]
    assert states == ["delivered_check", "delivered_check", "cancel_offered"]
    moved = [[t for t in orch.workflows.transitions(w.key) if t["event"] == "delivered"] for w in workflows]
    assert [len(t) for t in moved] == [1, 1, 0]
    assert [len([e for e in orch.workflows.applied_events(w.key) if e["kind"] == "delivered"]) for w in workflows] \
        == [1, 1, 1]
    assert [row["kind"] for row in orch.workflows.ignored_events(workflows[2].key)] == ["delivered"]


def test_stale_timer_after_reentry(store, clock):
    """A timer found due, then overtaken by a re-entry of the same state, does nothing."""
    orch = orchestrator(store)
    recent = [{"stage": "placed", "at": (clock() - timedelta(minutes=20)).isoformat()},
              {"stage": "picked_up", "at": (clock() - timedelta(minutes=5)).isoformat()}]
    project(store, snapshot(stage="picked_up", seq=3, eta=clock() + timedelta(minutes=40), timeline=recent))
    workflow = identified(orch, new_case(store), "where_is_my_order")
    assert workflow.state == "status_shared"
    first_version = workflow.timer_version

    clock.advance(minutes=6)
    assert orch.sweep_timers(clock()) == 1
    assert orch.sweep_timers(clock()) == 0  # one job per timer version
    assert orch.deliver_timer(workflow.key, first_version)[0].outcome == "moved"  # status_shared re-entered
    reentered = orch.workflows.workflow(workflow.key)
    assert (reentered.state, reentered.timer_version) == ("status_shared", first_version + 1)

    clock.advance(minutes=1)
    assert orch.deliver_timer(workflow.key, first_version)[0].outcome == "stale_timer"  # the old job, retried
    assert orch.deliver_timer(workflow.key, reentered.timer_version)[0].outcome == "stale_timer"  # not due yet
    assert orch.workflows.workflow(workflow.key).version == reentered.version


def test_a_timer_action_runs_once(store, clock):
    orch = orchestrator(store)
    project(store, snapshot())
    key = identified(orch, new_case(store), "wrong_items").key
    inputs.submit_form(orch, CUSTOMER, key, uuid.uuid4(), [("burger", 1)])
    waiting = orch.workflows.workflow(key)
    assert (waiting.state, waiting.timer_action) == ("awaiting_approval", "page_lead_once")
    clock.advance(minutes=31)
    assert orch.deliver_timer(key, waiting.timer_version)[0].outcome == "action"
    assert orch.deliver_timer(key, waiting.timer_version)[0].outcome == "stale_timer"
    after = orch.workflows.workflow(key)
    assert (after.state, after.context["actions_done"], after.timer_at) == ("awaiting_approval", ["page_lead_once"],
                                                                           None)
    assert after.sla_breached_at == clock()


RACE_ITERATIONS = 200


def test_timer_vs_form_race(scratch_database, reopen):
    """[race] The form arrives as its 24 h timer fires, in two processes (two pools), 200 times:
    exactly one transition leaves collect_items each time, and the loser changes nothing."""
    clock = Clock()
    store = CaseStore(scratch_database, clock=clock)
    other = CaseStore(reopen(scratch_database), clock=clock)
    remedies = RecordingRemedies()
    orch, other_orch = orchestrator(store, remedies), orchestrator(other, remedies)
    winners = []
    for iteration in range(RACE_ITERATIONS):
        order_id = f"order-{iteration}"
        project(store, snapshot(order_id=order_id, packing_exceptions=[("burger", 1)], at=clock()))
        key = identified(orch, new_case(store), "missing_items", order_id=order_id).key
        timer_version = orch.workflows.workflow(key).timer_version
        clock.advance(hours=24)  # the timer is due; the form is still within its 48 h window
        issued_before = len(remedies.requests)
        barrier, results, errors = threading.Barrier(2), {}, []

        def run(name, call):
            try:
                barrier.wait(5)
                results[name] = call()
            except Exception as error:  # reported below
                errors.append(error)

        threads = [threading.Thread(target=run, args=("form", lambda: inputs.submit_form(
                       orch, CUSTOMER, key, uuid.uuid4(), [("burger", 1)]))),
                   threading.Thread(target=run, args=("timer", lambda: other_orch.deliver_timer(key, timer_version)))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        assert errors == [], (iteration, errors)
        left = [t for t in orch.workflows.transitions(key) if t["from_state"] == "collect_items"]
        assert len(left) == 1, iteration
        final = orch.workflows.workflow(key)
        if left[0]["event"] == "form_submitted":
            assert results["timer"][0].outcome == "stale_timer", iteration
            assert final.state == "remedy_pending" and len(remedies.requests) == issued_before + 1, iteration
        else:
            assert results["form"][0].outcome == "terminal", iteration
            assert final.state == "closed" and len(remedies.requests) == issued_before, iteration
        winners.append(left[0]["event"])
        clock.advance(hours=25)  # past every other window, so each iteration starts clean
    assert len(winners) == RACE_ITERATIONS


def test_case_cannot_close_with_open_command(store):
    """close_case() is refused while a remedy, an approval or a command of the case is open (A16.3)."""
    orch = orchestrator(store)
    project(store, snapshot(packing_exceptions=[("burger", 1)]))
    case_id = new_case(store)
    key = identified(orch, case_id, "missing_items").key
    inputs.submit_form(orch, CUSTOMER, key, uuid.uuid4(), [("burger", 1)])
    assert orch.workflows.workflow(key).state == "remedy_pending"
    with pytest.raises(CaseHasOpenCommand, match="missing_items/1:remedy_pending"):
        with store.write(case_key(case_id)):
            orch.close_case(case_id)
    request = orch.workflows.workflow(key).context["remedy"]["request_id"]
    inputs.command_result(orch, key, "effect_confirmed", request, "granted")
    assert orch.workflows.workflow(key).state == "remedy_issued"
    with store.write(case_key(case_id)):
        orch.close_case(case_id)



def test_closing_a_case_closes_its_live_workflows(store):
    """Staff resolve the case while a claim waits for its form and a safety report is queued: the
    form that comes later issues nothing, and a second report is a new handoff (finding 12)."""
    remedies = RecordingRemedies()
    orch = orchestrator(store, remedies)
    project(store, snapshot(packing_exceptions=[("burger", 1)]))
    case_id = new_case(store)
    claim = identified(orch, case_id, "missing_items").key
    safety = open_workflow(orch, case_id, "allergy_safety").key
    assert orch.workflows.workflow(claim).state == "collect_items"
    assert orch.workflows.workflow(safety).state == "queued"
    with store.write(case_key(case_id)):
        orch.close_case(case_id, actor="support-1")
    for key in (claim, safety):
        workflow = orch.workflows.workflow(key)
        assert (workflow.state, workflow.terminal, workflow.timer_at) == ("closed", True, None)
        last = orch.workflows.transitions(key)[-1]
        assert (last["event"], last["to_state"], last["actor"]) == ("case_closed", "closed", "support-1")
    inputs.submit_form(orch, CUSTOMER, claim, uuid.uuid4(), [("burger", 1)])
    assert orch.workflows.workflow(claim).state == "closed"
    assert remedies.requests == []
    with store.write(case_key(case_id)):
        second, results = orch.open(case_id, "allergy_safety")
    assert second.key.instance == 2
    assert [result.effect for result in results] == ["hand_off_safety"]

def test_effect_refused_returns_to_a_person(store):
    orch = orchestrator(store)
    project(store, snapshot(packing_exceptions=[("burger", 1)]))
    key = identified(orch, new_case(store), "missing_items").key
    inputs.submit_form(orch, CUSTOMER, key, uuid.uuid4(), [("burger", 1)])
    request = orch.workflows.workflow(key).context["remedy"]["request_id"]
    inputs.command_result(orch, key, "effect_refused", request, "rejected")
    after = orch.workflows.workflow(key)
    assert (after.state, after.context["remedy"]["state"]) == ("awaiting_approval", "effect_refused")
    assert "auto_decision" not in after.context


def test_workflow_record_is_append_only(store, scratch_database):
    import psycopg
    orch = orchestrator(store)
    project(store, snapshot())
    key = identified(orch, new_case(store), "missing_items").key
    with scratch_database.connect() as db:
        for statement in ("UPDATE workflow_transitions SET to_state = 'closed'", "DELETE FROM workflow_events"):
            with pytest.raises(psycopg.IntegrityError):
                db.execute(statement)
    assert len(orch.workflows.transitions(key)) == 1


def test_key_is_sorted_reason_then_instance(store):
    orch = orchestrator(store)
    case_id = new_case(store)
    for reason in ("late", "account", "missing_items"):
        open_workflow(orch, case_id, reason)
    assert [w.reason for w in orch.workflows.workflows(case_id)] == ["account", "late", "missing_items"]
    assert WorkflowKey(case_id, "late", 1) in [w.key for w in orch.workflows.workflows(case_id)]


# --- review finding 4: a refused effect goes back to a person with the real amount -------------

def refused_auto_credit(store):
    remedies = RecordingRemedies()
    orch = orchestrator(store, remedies)
    project(store, snapshot(packing_exceptions=[("burger", 1)]))
    key = identified(orch, new_case(store), "missing_items").key
    inputs.submit_form(orch, CUSTOMER, key, uuid.uuid4(), [("burger", 1)])
    request = orch.workflows.workflow(key).context["remedy"]["request_id"]
    inputs.command_result(orch, key, "effect_refused", request, "rejected")
    return orch, remedies, key


def test_a_refused_automatic_credit_asks_a_person_for_the_same_credit(store):
    orch, remedies, key = refused_auto_credit(store)
    after = orch.workflows.workflow(key)
    assert after.state == "awaiting_approval"
    assert (after.context["proposal"]["rung"], after.context["proposal"]["amount_minor"]) == ("credit", 650)
    inputs.decide(orch, key, "demo-agent-301", True, decision_id="approve-1")
    assert orch.workflows.workflow(key).state == "remedy_pending"
    assert [(r.rung, r.amount_minor, r.tier) for r in remedies.requests] == [("credit", 650, "AUTO"),
                                                                               ("credit", 650, "SINGLE")]


def test_a_refused_automatic_credit_gives_the_packing_exception_back(store):
    orch, remedies, key = refused_auto_credit(store)
    [shortage] = orch.workflows.packing_exceptions("demo-order-2204")
    assert shortage.open_qty == 1


def test_a_remedy_of_nothing_is_never_issued(store):
    """An approval with no amount must not turn into a $0 credit that the customer is told about."""
    remedies = RecordingRemedies()
    orch = orchestrator(store, remedies)
    project(store, snapshot())
    key = identified(orch, new_case(store), "wrong_items").key
    with store.write(case_key(key.case_id)):
        workflow = orch.workflows.workflow(key, lock=True)
        orch.workflows.update_workflow(workflow.with_(state="awaiting_approval", context={}))
    with pytest.raises(RemedyInvalid):
        inputs.decide(orch, key, "demo-agent-301", True, decision_id="approve-0")
    assert orch.workflows.workflow(key).state == "awaiting_approval"
    assert remedies.requests == []


def test_timers_whose_jobs_exist_do_not_hide_later_timers(store, clock):
    """Nit 18: the sweep looks past due timers that already have their job (a failing one, say)."""
    orch = orchestrator(store)
    keys = [open_workflow(orch, new_case(store), "where_is_my_order").key for _ in range(3)]
    clock.advance(hours=25)
    assert orch.sweep_timers(clock(), limit=2) == 2            # the two oldest get their jobs
    assert orch.sweep_timers(clock(), limit=2) == 1            # and the third is not hidden behind them
    assert len(JobStore(store).jobs("workflow_timer")) == len(keys)
