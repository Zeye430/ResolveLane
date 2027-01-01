"""The simulators compose runs (llm-sim, payment-sim, order-sim) and the worker process."""

import threading

import anthropic
import pytest
from fastapi.testclient import TestClient

from resolvelane.domain.case import Issue
from resolvelane.llm import LLMProvider
from resolvelane.payments import send_due
from resolvelane.recognition import LLMTier
from resolvelane.refunds import RefundProposal
from resolvelane.resilience import CircuitBreaker
from resolvelane.services import support_desk
from resolvelane.services.support_chat import handle_message
from resolvelane.settings import Settings
from resolvelane.simulator import llm_sim, order_service, payment_service
from resolvelane.simulator.fixtures import ORDERS, POLICIES
from resolvelane.simulator.order_source import InMemoryOrderSource
from resolvelane.simulator.payment_provider import ProviderKeyMismatch, ProviderTimeout
from resolvelane.recognition import CascadeRecognizer, Rung
from resolvelane.reply_agent import ReplyAgent
from resolvelane.store import CaseStore
from resolvelane.worker.__main__ import run as run_worker

ORDERS_SOURCE = InMemoryOrderSource(ORDERS)


def llm_sim_provider() -> LLMProvider:
    client = anthropic.Anthropic(api_key="llm-sim", base_url="http://testserver",
                                 http_client=TestClient(llm_sim.create_service()), max_retries=0)
    return LLMProvider(client, "llm-sim-1", CircuitBreaker("llm-sim-test", 3, 30), "llm-sim")


def test_llm_sim_answers_recognition_reply_and_summary():
    recognition = llm_sim.answer("You classify customer messages for ...", "<message>\nMy wrap is missing\n</message>")
    assert recognition == '{"issues": ["missing_item"], "confidence": 0.9}'
    reply = llm_sim.answer("You write replies", "<reference_reply>\nA support agent will review it.\n</reference_reply>")
    assert reply == '{"reply": "A support agent will review it.", "sources": []}'
    assert "nothing is decided" in llm_sim.answer("You summarize", "messages")


def test_a_chat_turn_through_llm_sim_is_written_by_the_agent_and_metered():
    llm = llm_sim_provider()
    recognizer = CascadeRecognizer([Rung(LLMTier(llm.client, llm.model))])
    store = CaseStore()
    turn = handle_message(store, ORDERS_SOURCE, recognizer, "demo-customer-101", "One of my wraps is missing.",
                          order_id="demo-order-1001", reply_agent=ReplyAgent(llm, POLICIES))
    trace = store.get(turn.case_id).messages[1].trace
    assert (trace.recognition, trace.written_by, trace.issues) == ("llm", "agent", (Issue.MISSING_ITEM,))
    assert trace.usage.calls == 2 and trace.usage.input_tokens > 0 and trace.usage.output_tokens > 0


def test_workers_share_payment_sim():
    provider = payment_service.create_service()
    first = payment_service.HttpPaymentProvider("http://testserver", client=TestClient(provider))
    second = payment_service.HttpPaymentProvider("http://testserver", client=TestClient(provider))
    made = first.create_refund("payment-1", 950, "USD", "refund-1")
    assert made.succeeded and second.find_refund("payment-1") == made
    assert second.create_refund("payment-1", 950, "USD", "refund-1") == made  # idempotent
    assert second.find_refund("payment-2") is None
    with pytest.raises(ProviderKeyMismatch):
        second.create_refund("payment-1", 1200, "USD", "refund-1")


def test_payment_sim_timeouts_reach_the_worker_as_unknown_outcomes(monkeypatch):
    monkeypatch.setenv("RESOLVELANE_PAYMENT_FAULTS", "timeout_after")
    provider = payment_service.HttpPaymentProvider("http://testserver",
                                                   client=TestClient(payment_service.create_service()))
    with pytest.raises(ProviderTimeout):
        provider.create_refund("payment-1", 950, "USD", "refund-1")
    assert provider.find_refund("payment-1").succeeded  # made despite the timeout: reconcile, never resend


def test_order_sim_serves_the_fixtures():
    client = TestClient(order_service.create_service())
    assert client.get("/orders/demo-order-1001").json()["order_id"] == "demo-order-1001"
    assert client.get("/orders/nope").status_code == 404
    assert {order["order_id"] for order in client.get("/customers/demo-customer-101/orders").json()} >= \
        {"demo-order-1001"}


def test_the_worker_sends_due_payments_and_beats(scratch_database, reopen, tmp_path, monkeypatch):
    store = CaseStore(scratch_database)
    case = store.new_case("demo-customer-101")
    case.order_id = "demo-order-1001"
    store.commit(case)
    refund = support_desk.propose_refund(store, ORDERS_SOURCE, "demo-agent-301", case.case_id,
                                         RefundProposal((("item-1", 1),), False, "Missing"))
    support_desk.approve_refund(store, ORDERS_SOURCE, "demo-agent-302", refund.refund_id, 1)

    stop, heartbeat = threading.Event(), tmp_path / "heartbeat"
    monkeypatch.setattr("resolvelane.worker.__main__.POLL_SECONDS", 0.05)
    settings = Settings(database_url=scratch_database.url, service="worker")
    # The worker's own store reads the same schema the test wrote to.
    def worker_store(settings):
        own = CaseStore(reopen(scratch_database))
        return own
    monkeypatch.setattr("resolvelane.worker.__main__.load_case_store", worker_store)
    thread = threading.Thread(target=run_worker, args=(stop, settings, heartbeat))
    thread.start()
    for _ in range(100):
        if store.get(case.case_id).refunds[0].payment.status.value == "succeeded":
            break
        stop.wait(0.05)
    stop.set()
    thread.join(5)
    assert store.get(case.case_id).refunds[0].payment.status.value == "succeeded"
    assert heartbeat.exists() and not thread.is_alive()
