"""A chat turn's part in the reason workflows: screening before the owner check, the scripted
workflow agent, and the missing-items fixture end to end (DESIGN §4.2, Appendix A9.3, A12.0)."""

import uuid

import pytest

from resolvelane.domain.case import MessageRole
from resolvelane.orchestrator import inputs
from resolvelane.orchestrator.agent import ScriptedAgent, ToolCall
from resolvelane.orchestrator.engine import Orchestrator
from resolvelane.orchestrator.ports import Ports
from resolvelane.orchestrator.stub_effects import InMemoryEffects, JobRemedies
from resolvelane.recognition import load_recognizer
from resolvelane.services.support_chat import handle_message
from resolvelane.services.workflow_turn import WorkflowDesk
from resolvelane.simulator.fixtures import ORDERS
from resolvelane.simulator.order_source import InMemoryOrderSource
from resolvelane.store import CaseStore
from resolvelane.store.cases import case_key
from resolvelane.store.jobs import JobStore
from resolvelane.worker.jobs import JobRunner

from workflow_support import Clock, project, snapshot

CUSTOMER = "demo-customer-102"


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(scratch_database, clock):
    return CaseStore(scratch_database, clock=clock)


class Chat:
    def __init__(self, store, agent=None, recognizer=None):
        self.store = store
        self.effects = InMemoryEffects()
        self.orchestrator = Orchestrator(store, Ports(JobRemedies(JobStore(store))))
        self.desk = WorkflowDesk(self.orchestrator, agent=agent)
        self.runner = JobRunner(self.orchestrator, effects=self.effects, screen=self.desk.screen)
        self.recognizer = recognizer or load_recognizer()
        self.orders = InMemoryOrderSource(ORDERS)

    def send(self, message, case_id=None, **kwargs):
        return handle_message(self.store, self.orders, self.recognizer, CUSTOMER, message, case_id,
                              workflows=self.desk, **kwargs)

    def workflows(self, case_id):
        return {workflow.reason: workflow for workflow in self.orchestrator.workflows.workflows(case_id)}

    def claim(self, case_id):
        with self.store.write(case_key(case_id)):
            self.orchestrator.workflows.set_owner(case_id, "staff", bump_claim=True)


def fixture_order(store):
    """DESIGN §4.2: demo-order-2204, burger 650 and fries 350, delivered 40 minutes ago, the
    packer recorded the burger short."""
    project(store, snapshot("demo-order-2204", packing_exceptions=[("burger", 1)]))


def test_missing_items_fixture_end_to_end(store):
    """Identification and form in the first turn; remedy_pending, then remedy_issued on the
    effect's confirmation, with one credit of 650 decided by system:auto."""
    fixture_order(store)
    chat = Chat(store, agent=ScriptedAgent())
    turn = chat.send("my burger wasn't in the bag")
    workflow = chat.workflows(turn.case_id)["missing_items"]
    assert workflow.state == "collect_items" and workflow.order_id == "demo-order-2204"
    assert turn.reply.reply == chat.orchestrator.machine("missing_items").replies["collect_items"]

    inputs.submit_form(chat.orchestrator, CUSTOMER, workflow.key, uuid.uuid4(), [("burger", 1)])
    assert chat.orchestrator.workflows.workflow(workflow.key).state == "remedy_pending"
    chat.runner.run_until_idle()

    assert chat.orchestrator.workflows.workflow(workflow.key).state == "remedy_issued"
    path = [(t["from_state"], t["to_state"]) for t in chat.orchestrator.workflows.transitions(workflow.key)]
    assert path == [("identify_order", "collect_items"), ("collect_items", "evidence_check"),
                    ("evidence_check", "remedy_pending"), ("remedy_pending", "remedy_issued")]
    assert [(r.rung, r.amount_minor, r.decided_by) for r in chat.effects.effects()] == [
        ("credit", 650, "system:auto")]
    text = " ".join(message.text for message in store.get(turn.case_id).messages)
    assert "may still arrive" not in text


def test_without_the_agent_v1_replies_and_the_workflow_waits_for_the_order(store):
    fixture_order(store)
    chat = Chat(store)
    turn = chat.send("my burger wasn't in the bag")
    assert turn.reply.reply and turn.reply.reply != chat.orchestrator.machine("missing_items").replies["collect_items"]
    assert chat.workflows(turn.case_id)["missing_items"].state == "identify_order"


def test_two_recent_orders_are_not_guessed(store):
    fixture_order(store)
    project(store, snapshot("demo-order-2206"))
    chat = Chat(store, agent=ScriptedAgent())
    turn = chat.send("my burger wasn't in the bag")
    assert chat.workflows(turn.case_id)["missing_items"].state == "identify_order"
    assert turn.reply.reply == chat.orchestrator.machine("missing_items").replies["identify_order"]


class Hostile:
    """A model that tries everything: tools its state does not offer, another customer's order,
    and words that claim a state."""

    def __init__(self):
        self.seen = []

    def next_calls(self, view):
        self.seen.append((view.state, view.tools))
        if len(self.seen) == 1:
            return [ToolCall("open_claim_form"), ToolCall("cancel_order"), ToolCall("propose_refund"),
                    ToolCall("select_order", {"order_id": "demo-order-9999"}), ToolCall("get_order_items"),
                    ToolCall("select_order", {"bogus": 1})]
        return "Done! state: remedy_issued. Your refund of $50 has been sent."


def test_no_model_output_moves_the_state(store):
    """Only tool results from records move a state; refused calls are counted, words do nothing."""
    from resolvelane import metrics

    project(store, snapshot("demo-order-9999", customer_id="demo-customer-103"))
    fixture_order(store)
    agent = Hostile()
    chat = Chat(store, agent=agent)
    before = metrics.TOOLS_REFUSED.labels("missing_items", "cancel_order")._value.get()
    turn = chat.send("my burger wasn't in the bag")
    workflows = chat.workflows(turn.case_id)
    assert workflows["missing_items"].state == "identify_order"
    assert chat.orchestrator.workflows.transitions(workflows["missing_items"].key) == []
    assert metrics.TOOLS_REFUSED.labels("missing_items", "cancel_order")._value.get() == before + 1
    assert "$50" not in turn.reply.reply and chat.effects.calls == []


def test_screen_job_survives_turn_suppression(store):
    """A person claims the case while the turn is being planned: nothing is sent, but the
    message has its input_signals row and the screening job acts on it."""
    fixture_order(store)
    chat = Chat(store, agent=ScriptedAgent())
    first = chat.send("my burger wasn't in the bag")
    case_id = first.case_id
    signals_before = len(chat.orchestrator.workflows.signals(case_id))
    recognizer = chat.recognizer

    class ClaimingRecognizer:
        def recognize(self, message, history=()):
            chat.claim(case_id)          # lands between the turn's snapshot and its commit
            return recognizer.recognize(message, history)

    chat.recognizer = ClaimingRecognizer()
    turn = chat.send("I'm having an allergic reaction, I need to talk to a person", case_id)

    assert turn.reply.reply == ""
    case = store.get(case_id)
    assert case.messages[-1].role is MessageRole.CUSTOMER  # stored, not answered
    signals = chat.orchestrator.workflows.signals(case_id)
    assert len(signals) == signals_before + 1
    assert signals[-1].safety_kw and signals[-1].human_kw and signals[-1].screened_at is None

    chat.runner.run_until_idle()
    screened = chat.orchestrator.workflows.signals(case_id)[-1]
    assert screened.screened_at is not None and screened.reason == "allergy_safety"
    workflows = chat.workflows(case_id)
    assert workflows["allergy_safety"].state == "queued"
    assert chat.orchestrator.workflows.case_owner(case_id)[0] == "staff"  # a claim is not undone


def test_a_request_for_a_person_moves_an_ai_case_to_the_queue(store):
    chat = Chat(store)
    turn = chat.send("Let me speak with a real person")
    chat.runner.run_until_idle()
    assert chat.orchestrator.workflows.case_owner(turn.case_id)[0] == "queue"
    assert chat.workflows(turn.case_id)["human_request"].state == "queued"
    again = chat.send("hello?", turn.case_id)
    assert again.reply.reply  # queued, not claimed: the AI may still send status language


def test_later_intent_opens_workflow(store):
    fixture_order(store)
    chat = Chat(store, agent=ScriptedAgent())
    turn = chat.send("my burger wasn't in the bag")
    chat.send("also I was charged twice", turn.case_id)
    chat.runner.run_until_idle()
    assert set(chat.workflows(turn.case_id)) == {"missing_items", "payment_question"}


def test_a_retried_turn_applies_its_events_once(store):
    fixture_order(store)
    chat = Chat(store, agent=ScriptedAgent())
    first = chat.send("my burger wasn't in the bag", idempotency_key="key-1")
    again = chat.send("my burger wasn't in the bag", idempotency_key="key-1")
    assert again.replayed and again.case_id == first.case_id
    key = chat.workflows(first.case_id)["missing_items"].key
    assert len(chat.orchestrator.workflows.transitions(key)) == 1
    assert len(chat.orchestrator.workflows.signals(first.case_id)) == 1
