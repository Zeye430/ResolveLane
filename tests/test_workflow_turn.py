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
from resolvelane.services.workflow_turn import WorkflowDesk, workflow_orchestrator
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
        self.orchestrator = workflow_orchestrator(store)   # as the API and the worker build it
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


# --- the HTTP surface -------------------------------------------------------------------------

TOKENS = {"test-token-demo-customer-102-xxxxxxxx": {"subject_id": "demo-customer-102", "role": "customer"},
          "test-token-demo-customer-103-xxxxxxxx": {"subject_id": "demo-customer-103", "role": "customer"},
          "test-token-demo-agent-301-xxxxxxxxxxx": {"subject_id": "demo-agent-301", "role": "support_agent"}}


class Api:
    def __init__(self, store, monkeypatch):
        from fastapi.testclient import TestClient

        from resolvelane.access import TokenRegistry
        from resolvelane.api import create_app
        from resolvelane.settings import Settings

        monkeypatch.setenv("RESOLVELANE_WORKFLOW_AGENT", "scripted")
        self.app = create_app(TokenRegistry(TOKENS), case_store=store, settings=Settings.from_env())
        self.client = TestClient(self.app)
        self.desk = WorkflowDesk(workflow_orchestrator(store))

    def __call__(self, method, path, who="demo-customer-102", expect=200, **kwargs):
        token = next(token for token, account in TOKENS.items() if account["subject_id"] == who)
        response = self.client.request(method, path, headers={"Authorization": f"Bearer {token}"}, **kwargs)
        assert response.status_code == expect, response.text
        return response.json()


def test_the_missing_items_flow_over_http(store, monkeypatch):
    fixture_order(store)
    api = Api(store, monkeypatch)
    turn = api("POST", "/api/v1/chat", json={"message": "my burger wasn't in the bag", "reason": "missing_items"})
    case_id = turn["case_id"]
    [workflow] = api("GET", f"/api/v1/cases/{case_id}/workflows")["workflows"]
    assert (workflow["state"], workflow["form"], workflow["order_id"]) == (
        "collect_items", "missing_items_form", "demo-order-2204")
    assert turn["reply"] == workflow["reply"]
    api("GET", f"/api/v1/cases/{case_id}/workflows", who="demo-customer-103", expect=404)

    form = f"/api/v1/cases/{case_id}/workflows/missing_items/1/form"
    api("POST", form, json={"form_id": str(uuid.uuid4()), "items": [{"item_id": "pizza", "quantity": 1}]},
        expect=409)
    api("POST", form, who="demo-customer-103", expect=404,
        json={"form_id": str(uuid.uuid4()), "items": [{"item_id": "burger", "quantity": 1}]})
    after = api("POST", form, json={"form_id": str(uuid.uuid4()), "items": [{"item_id": "burger", "quantity": 1}]})
    assert after["state"] == "remedy_pending"

    # The desk cannot resolve the case while the credit is in flight (A16.3).
    resolve = f"/api/v1/support/cases/{case_id}/resolution"
    api("POST", resolve, who="demo-agent-301", json={"note": "done"}, expect=409)
    effects = InMemoryEffects()
    JobRunner(api.desk.orchestrator, effects=effects).run_until_idle()
    assert api("GET", f"/api/v1/cases/{case_id}/workflows")["workflows"][0]["state"] == "remedy_issued"
    assert [(r.rung, r.amount_minor) for r in effects.effects()] == [("credit", 650)]
    api("POST", resolve, who="demo-agent-301", json={"note": "done"})


def test_buttons_and_order_selection_over_http(store, monkeypatch):
    fixture_order(store)
    project(store, snapshot("demo-order-2206"))
    api = Api(store, monkeypatch)
    turn = api("POST", "/api/v1/chat", json={"message": "my burger wasn't in the bag"})
    base = f"/api/v1/cases/{turn['case_id']}/workflows/missing_items/1"
    assert api("GET", f"/api/v1/cases/{turn['case_id']}/workflows")["workflows"][0]["state"] == "identify_order"
    api("POST", f"{base}/order", json={"order_id": "demo-order-9999"}, expect=404)
    assert api("POST", f"{base}/order", json={"order_id": "demo-order-2204"})["state"] == "collect_items"
    api("POST", f"{base}/actions", json={"action": "explode", "action_id": "a"}, expect=422)
    api("POST", "/api/v1/chat", json={"message": "hi", "reason": "refund_me"}, expect=422)



# --- review finding 3: safety and requests for a person reach the staff queue -------------------

def queue_ids(api):
    return [entry["case_id"] for entry in api("GET", "/api/v1/support/cases", who="demo-agent-301")["cases"]]


@pytest.mark.parametrize("message", ["I'm having an allergic reaction", "Let me speak with a real person"])
def test_a_safety_report_or_a_request_for_a_person_reaches_the_staff_queue(store, monkeypatch, caplog, message):
    api = Api(store, monkeypatch)
    turn = api("POST", "/api/v1/chat", json={"message": message})
    assert turn["case_status"] == "needs_review"
    assert turn["case_id"] in queue_ids(api)
    assert api.desk.orchestrator.workflows.case_owner(turn["case_id"])[0] == "queue"
    if "allergic" in message:
        assert any("page team=safety" in record.getMessage() for record in caplog.records)


def test_a_safety_report_screened_on_a_claimed_case_still_reaches_the_queue(store):
    """The screening job's path: the case is claimed, the turn says nothing, the safety workflow
    the job opens still puts the case in front of a person."""
    chat = Chat(store)
    first = chat.send("hello")
    chat.claim(first.case_id)
    chat.send("I'm having an allergic reaction", first.case_id)
    chat.runner.run_until_idle()
    assert store.get(first.case_id).status.value == "needs_review"
    assert chat.orchestrator.workflows.case_owner(first.case_id)[0] == "staff"   # the claim stands


def test_an_unsafe_courier_report_over_http_goes_to_safety(store, monkeypatch):
    fixture_order(store)
    api = Api(store, monkeypatch)
    turn = api("POST", "/api/v1/chat", json={"message": "the driver was rude", "reason": "courier_problem",
                                             "order_id": "demo-order-2204"})
    form = f"/api/v1/cases/{turn['case_id']}/workflows/courier_problem/1/form"
    api("POST", form, json={"form_id": str(uuid.uuid4()), "items": [], "details": {"category": "bogus"}},
        expect=422)
    after = api("POST", form, json={"form_id": str(uuid.uuid4()), "items": [], "details": {"category": "unsafe"}})
    assert after["state"] == "queued"
    assert turn["case_id"] in queue_ids(api)


@pytest.mark.parametrize("message", ["I can\u2019t breathe", "my throat is closing up",
                                     "I'm throwing up after eating it", "I CAN'T BREATHE"])
def test_safety_keywords_catch_what_phones_type(message):
    from resolvelane.orchestrator.classifier import ReasonClassifier, keyword_signals

    assert keyword_signals(message).safety
    assert "allergy_safety" in ReasonClassifier().classify(message).reasons


def test_a_high_model_safety_score_acts_even_without_the_label():
    from resolvelane.orchestrator.classifier import ModelAnswer, ReasonClassifier

    answer = ModelAnswer(("quality_damage",), ("quality_damage",), 0.97)
    assert "allergy_safety" in ReasonClassifier().classify("the food was off", model_answer=answer).reasons
    low = ModelAnswer(("quality_damage",), ("quality_damage",), 0.2)
    assert "allergy_safety" not in ReasonClassifier().classify("the food was off", model_answer=low).reasons


# --- review finding 11: one claim, one compensation path ------------------------------------------

class DraftsARefund:
    """v1's reply agent, drafting a refund proposal for the missing item."""

    def draft(self, request):
        from resolvelane.refunds import RefundProposal
        from resolvelane.reply_agent import AgentDraft

        return AgentDraft("A support agent will review your refund request.", None, [], 1,
                          refund_proposal=RefundProposal((("item-1", 1),), False, "Missing rice bowl"))


WRAP = {"item_id": "item-1", "name": "Vegetable wrap", "quantity": 2, "unit_price_minor": 950}


def wrap_chat(store, agent):
    project(store, snapshot("demo-order-1001", customer_id="demo-customer-101", items=[WRAP],
                            packing_exceptions=[("item-1", 1)]))
    chat = Chat(store, agent=agent)
    turn = handle_message(store, chat.orders, chat.recognizer, "demo-customer-101", "A wrap is missing",
                          None, "demo-order-1001", DraftsARefund(), workflows=chat.desk)
    return chat, turn


def test_a_v1_refund_draft_is_dropped_when_the_workflow_agent_owns_the_claim(store):
    """The missing-items workflow compensates through its own path (form, evidence, remedy); v1's
    drafted refund for the same item would pay it a second time (the reviewer's 950 + 950)."""
    chat, turn = wrap_chat(store, ScriptedAgent())
    assert "missing_items" in chat.workflows(turn.case_id)
    case = store.get(turn.case_id)
    assert case.refunds == [] and any("refund draft was not recorded" in note for note in case.review_notes)


def test_with_v1_replies_a_drafted_refund_keeps_the_workflow_from_paying_automatically(store):
    """Without the workflow agent, v1's refund path owns the money: the workflow's form then goes
    to a person instead of an automatic credit for the same item."""
    chat, turn = wrap_chat(store, None)
    assert len(store.get(turn.case_id).refunds) == 1
    key = chat.workflows(turn.case_id)["missing_items"].key
    inputs.select_order(chat.orchestrator, "demo-customer-101", key, "demo-order-1001", action_id="pick")
    inputs.submit_form(chat.orchestrator, "demo-customer-101", key, uuid.uuid4(), [("item-1", 1)])
    chat.runner.run_until_idle()
    assert chat.orchestrator.workflows.workflow(key).state == "awaiting_approval"
    assert chat.effects.calls == []


# --- review finding 5: every action and form works over HTTP --------------------------------------

def chat_workflow(api, message, reason, order_id="demo-order-2204"):
    turn = api("POST", "/api/v1/chat", json={"message": message, "reason": reason, "order_id": order_id})
    return turn["case_id"], f"/api/v1/cases/{turn['case_id']}/workflows/{reason}/1"


def test_an_address_change_over_http(store, monkeypatch):
    from datetime import timedelta as minutes_from

    from workflow_support import T0

    project(store, snapshot("demo-order-2205", stage="placed", eta=T0 + minutes_from(minutes=40)))
    api = Api(store, monkeypatch)
    _, base = chat_workflow(api, "I need to change my address", "order_change", "demo-order-2205")
    api("POST", f"{base}/actions", json={"action": "confirm_change", "action_id": "c0"}, expect=422)
    after = api("POST", f"{base}/actions", json={"action": "confirm_change", "action_id": "c1",
                                                 "change": {"kind": "address", "value": "1 New St"}})
    assert after["state"] == "change_requested"


def test_a_partial_refund_request_over_http_carries_its_amount(store, monkeypatch):
    from datetime import timedelta as minutes_from

    from workflow_support import T0

    project(store, snapshot(eta=T0 - minutes_from(minutes=70)))
    api = Api(store, monkeypatch)
    case_id, base = chat_workflow(api, "my order was really late", "late")
    api("POST", f"{base}/actions", json={"action": "partial_refund", "action_id": "p0"}, expect=422)
    after = api("POST", f"{base}/actions", json={"action": "partial_refund", "action_id": "p1", "amount_minor": 400})
    assert after["state"] == "awaiting_approval"
    [workflow] = api.desk.orchestrator.workflows.workflows(case_id)
    assert (workflow.context["proposal"]["rung"], workflow.context["proposal"]["amount_minor"]) == ("partial_refund", 400)


def test_a_late_form_without_items_and_a_damage_photo_over_http(store, monkeypatch):
    from datetime import timedelta as minutes_from

    from workflow_support import T0

    project(store, snapshot(eta=T0 - minutes_from(minutes=70)))
    api = Api(store, monkeypatch)
    _, base = chat_workflow(api, "my order was really late", "late")
    assert api("POST", f"{base}/form", json={"form_id": str(uuid.uuid4())})["state"] == "remedy_pending"

    case_id, base = chat_workflow(api, "the soup spilled", "quality_damage")
    form_id = uuid.uuid4()
    api("POST", f"{base}/form", json={"form_id": str(form_id), "items": [{"item_id": "burger", "quantity": 1}],
                                      "photo_key": "uploads/case/photo-1.jpg"})
    assert api.desk.orchestrator.workflows.form(form_id).photo_key == "uploads/case/photo-1.jpg"


# --- review finding 6: the customer answers "which order?" in the chat ----------------------------

def test_naming_the_order_in_a_later_message_identifies_it(store):
    fixture_order(store)
    project(store, snapshot("demo-order-2206"))
    chat = Chat(store, agent=ScriptedAgent())
    turn = chat.send("my burger wasn't in the bag")
    assert chat.workflows(turn.case_id)["missing_items"].state == "identify_order"
    chat.send("demo-order-2204", turn.case_id)
    workflow = chat.workflows(turn.case_id)["missing_items"]
    assert (workflow.state, workflow.order_id) == ("collect_items", "demo-order-2204")


def test_naming_the_order_in_the_first_message_identifies_it(store):
    fixture_order(store)
    project(store, snapshot("demo-order-2206"))
    chat = Chat(store, agent=ScriptedAgent())
    turn = chat.send("my burger wasn't in the bag, order demo-order-2204")
    assert chat.workflows(turn.case_id)["missing_items"].state == "collect_items"


def test_a_payment_question_in_chat_reads_the_orders_charge(store):
    """Finding 14: the chat path opens payment_question without an order; the order is identified
    first, and the explanation stands on a charge that was read."""
    fixture_order(store)
    chat = Chat(store, agent=ScriptedAgent())
    turn = chat.send("I was charged twice, what is this charge?")
    workflow = chat.workflows(turn.case_id)["payment_question"]
    assert (workflow.state, workflow.order_id) == ("explained", "demo-order-2204")
    read = [row for row in chat.orchestrator.workflows.transitions(workflow.key) if row["event"] == "charges_read"]
    assert len(read) == 1
    assert workflow.context["events"]["charges_read"]["payment"]["amount_minor"] == 1000


def test_no_charge_read_means_no_explanation(store):
    """Two recent orders and none named: the agent asks which order; nothing is explained."""
    fixture_order(store)
    project(store, snapshot("demo-order-2299"))
    chat = Chat(store, agent=ScriptedAgent())
    turn = chat.send("I was charged twice, what is this charge?")
    workflow = chat.workflows(turn.case_id)["payment_question"]
    assert workflow.state == "identify_order"
    toolbox_result = __import__("resolvelane.orchestrator.agent", fromlist=["ToolBox"]).ToolBox(
        chat.orchestrator, CUSTOMER, workflow, "turn-x").call(ToolCall("get_charges"))
    assert toolbox_result.event is None


def test_a_remedy_of_nothing_answers_409_not_500(store, monkeypatch):
    """Recheck C: should a rule ever reach a remedy of nothing (here the nothing_to_release guard
    is switched off), the API answers 409 and applies nothing, over the order picker and in chat."""
    from resolvelane.orchestrator import rules

    project(store, snapshot("demo-order-2207", stage="cancelled", payment_state="authorized",
                            items=[{"item_id": "tea", "name": "Tea", "quantity": 1, "unit_price_minor": 0}]))
    project(store, snapshot("demo-order-2208", stage="placed"))   # two recent orders: the agent asks which
    monkeypatch.setitem(rules.GUARDS, "nothing_to_release", lambda step: False)
    api = Api(store, monkeypatch)
    turn = api("POST", "/api/v1/chat", json={"message": "cancel my order", "reason": "cancellation"})
    path = f"/api/v1/cases/{turn['case_id']}/workflows/cancellation/1/order"
    api("POST", path, json={"order_id": "demo-order-2207"}, expect=409)
    [workflow] = api("GET", f"/api/v1/cases/{turn['case_id']}/workflows")["workflows"]
    assert workflow["state"] == "identify_order"
    api("POST", "/api/v1/chat", json={"message": "cancel demo-order-2207", "case_id": turn["case_id"]},
        expect=409)


def test_an_empty_missing_items_form_over_http_is_409(store, monkeypatch):
    fixture_order(store)
    api = Api(store, monkeypatch)
    turn = api("POST", "/api/v1/chat", json={"message": "my burger wasn't in the bag", "reason": "missing_items"})
    form = f"/api/v1/cases/{turn['case_id']}/workflows/missing_items/1/form"
    api("POST", form, json={"form_id": str(uuid.uuid4()), "items": []}, expect=409)


def test_a_turn_v1_sends_for_review_still_screens_with_the_picked_reason(store):
    """Found while testing the recheck: v1's review reason ("Rules: ... needs a support agent")
    overwrote the picked reason, so the screening job failed on an unknown reason."""
    project(store, snapshot("demo-order-1001", customer_id="demo-customer-101", items=[WRAP]))
    chat = Chat(store)
    turn = handle_message(store, chat.orders, chat.recognizer, "demo-customer-101", "One of my wraps is missing.",
                          None, "demo-order-1001", reason="missing_items", workflows=chat.desk)
    assert turn.case_status == "needs_review"
    chat.runner.run_until_idle()
    screens = JobStore(store).jobs("screen_input")
    assert screens and all((row["state"], row["attempts"], row["last_error"]) == ("done", 1, None) for row in screens)
