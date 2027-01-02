"""One compensation per claim across v1's refunds and the workflows' remedies (recheck decision 1).

Each test is a row of the reviewer's table that P1 can reach. v1's refund path now refuses, or
drops its draft, when the order already has a workflow remedy that is pending or issued; an
automatic decision counts every remedy on the order, whoever decided it and for whichever reason.
The single ledger across both paths is P2's.
"""

import uuid
from datetime import timedelta

import pytest

from resolvelane.orchestrator import inputs
from resolvelane.orchestrator.agent import ScriptedAgent
from resolvelane.refunds import RefundProposal
from resolvelane.services import support_desk
from resolvelane.services.support_chat import handle_message
from resolvelane.store import CaseStore

from test_workflow_turn import WRAP, Chat, DraftsARefund
from workflow_support import Clock, new_case, open_workflow, project, snapshot

CUSTOMER, ORDER = "demo-customer-101", "demo-order-1001"
ONE_WRAP = RefundProposal((("item-1", 1),), False, "Missing wrap")


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(scratch_database, clock):
    return CaseStore(scratch_database, clock=clock)


def wrap_order(store):
    project(store, snapshot(ORDER, customer_id=CUSTOMER, items=[WRAP], packing_exceptions=[("item-1", 1)]))


def auto_credit(chat, case_id=None):
    """The missing-items workflow's automatic credit of 950 for one wrap, issued."""
    key = open_workflow(chat.orchestrator, case_id or new_case(chat.store, CUSTOMER), "missing_items").key
    inputs.select_order(chat.orchestrator, CUSTOMER, key, ORDER, action_id=f"pick-{key}")
    inputs.submit_form(chat.orchestrator, CUSTOMER, key, uuid.uuid4(), [("item-1", 1)])
    chat.runner.run_until_idle()
    assert chat.orchestrator.workflows.workflow(key).state == "remedy_issued"
    assert [(r.rung, r.amount_minor) for r in chat.effects.effects()] == [("credit", 950)]
    return key


def v1_case(chat):
    """A v1 case about the order, as a chat turn with v1's rule replies makes it."""
    turn = handle_message(chat.store, chat.orders, chat.recognizer, CUSTOMER, "One of my wraps is missing.",
                          None, ORDER)
    return turn.case_id


def test_after_an_automatic_credit_staff_cannot_propose_a_v1_refund(store):
    """Row 1: automatic credit, then staff propose (and would approve) a v1 refund."""
    wrap_order(store)
    chat = Chat(store)
    auto_credit(chat)
    case_id = v1_case(chat)
    with pytest.raises(support_desk.RefundConflict, match="credit of 9.50 USD"):
        support_desk.propose_refund(store, chat.orders, "demo-agent-301", case_id, ONE_WRAP)
    assert store.get(case_id).refunds == []


def test_a_v1_refund_is_not_approved_once_the_order_has_a_workflow_remedy(store):
    """Row 1, approval side: the v1 proposal came first, then a person approved a workflow remedy
    for the order (wrong_items); approving the v1 refund is refused."""
    wrap_order(store)
    chat = Chat(store)
    case_id = v1_case(chat)
    refund = support_desk.propose_refund(store, chat.orders, "demo-agent-301", case_id, ONE_WRAP)
    key = open_workflow(chat.orchestrator, new_case(store, CUSTOMER), "wrong_items").key
    inputs.select_order(chat.orchestrator, CUSTOMER, key, ORDER, action_id="pick")
    inputs.submit_form(chat.orchestrator, CUSTOMER, key, uuid.uuid4(), [("item-1", 1)])
    inputs.decide(chat.orchestrator, key, "demo-agent-302", True, "d1")
    assert chat.orchestrator.workflows.workflow(key).state == "remedy_pending"
    with pytest.raises(support_desk.RefundConflict, match="wrong_items"):
        support_desk.approve_refund(store, chat.orders, "demo-agent-302", refund.refund_id, 1)


@pytest.mark.parametrize("same_case", [True, False])
def test_with_the_agent_off_a_v1_draft_after_an_automatic_credit_is_dropped(store, same_case):
    """Row 2: the workflow agent is off; after the automatic credit v1 drafts a refund for the
    same wrap, on the same case or a new one: the draft is not recorded."""
    wrap_order(store)
    chat = Chat(store, agent=None)
    first = handle_message(store, chat.orders, chat.recognizer, CUSTOMER, "A wrap is missing", None, ORDER,
                           workflows=chat.desk)
    auto_credit(chat, first.case_id)
    turn = handle_message(store, chat.orders, chat.recognizer, CUSTOMER, "Still missing my wrap",
                          first.case_id if same_case else None, ORDER, DraftsARefund(), workflows=chat.desk)
    case = store.get(turn.case_id)
    assert case.refunds == []
    assert any("refund draft was not recorded" in note for note in case.review_notes)


def test_with_the_agent_on_a_v1_draft_after_the_workflow_closed_is_dropped(store, clock):
    """Row 3: the money workflow closed 24 hours after its credit; v1's draft is still not recorded."""
    wrap_order(store)
    chat = Chat(store, agent=ScriptedAgent())
    first = handle_message(store, chat.orders, chat.recognizer, CUSTOMER, "A wrap is missing", None, ORDER,
                           workflows=chat.desk)
    key = chat.workflows(first.case_id)["missing_items"].key
    inputs.submit_form(chat.orchestrator, CUSTOMER, key, uuid.uuid4(), [("item-1", 1)])
    chat.runner.run_until_idle()
    clock.advance(hours=25)
    chat.runner.run_until_idle()
    assert chat.orchestrator.workflows.workflow(key).state == "closed"
    turn = handle_message(store, chat.orders, chat.recognizer, CUSTOMER, "I want a refund for the wrap",
                          first.case_id, ORDER, DraftsARefund(), workflows=chat.desk)
    assert store.get(turn.case_id).refunds == []


def test_a_remedy_a_person_approved_blocks_an_automatic_one_for_the_same_item(store):
    """Row 5: wrong_items approved by a person, then missing_items for the same wrap: a person
    decides the second claim; nothing is issued automatically."""
    wrap_order(store)
    chat = Chat(store)
    key = open_workflow(chat.orchestrator, new_case(store, CUSTOMER), "wrong_items").key
    inputs.select_order(chat.orchestrator, CUSTOMER, key, ORDER, action_id="pick")
    inputs.submit_form(chat.orchestrator, CUSTOMER, key, uuid.uuid4(), [("item-1", 1)])
    inputs.decide(chat.orchestrator, key, "demo-agent-302", True, "d1")
    chat.runner.run_until_idle()
    assert chat.orchestrator.workflows.workflow(key).state == "remedy_issued"
    second = open_workflow(chat.orchestrator, new_case(store, CUSTOMER), "missing_items").key
    inputs.select_order(chat.orchestrator, CUSTOMER, second, ORDER, action_id="pick-2")
    inputs.submit_form(chat.orchestrator, CUSTOMER, second, uuid.uuid4(), [("item-1", 1)])
    assert chat.orchestrator.workflows.workflow(second).state == "awaiting_approval"
    assert [r.decided_by for r in chat.effects.effects()] == ["demo-agent-302"]
