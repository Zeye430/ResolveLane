"""The simulators compose runs (llm-sim, payment-sim, order-sim) and the worker process."""

import threading
import time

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
from resolvelane.simulator.payment_provider import ProviderKeyMismatch, ProviderTimeout, SimulatedPaymentProvider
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


def test_the_worker_beats_after_each_payment_and_stops_between_them(scratch_database, reopen, tmp_path,
                                                                     monkeypatch):
    """A slow provider must not make a working worker look dead, and a stop request is honoured
    between two payments of a pass rather than after all of them."""
    store = CaseStore(scratch_database)
    for item in ("item-1", "item-1", "item-2"):  # three refunds within the order's caps
        case = store.new_case("demo-customer-101")
        case.order_id = "demo-order-1001"
        store.commit(case)
        refund = support_desk.propose_refund(store, ORDERS_SOURCE, "demo-agent-301", case.case_id,
                                             RefundProposal(((item, 1),), False, "Missing"))
        support_desk.approve_refund(store, ORDERS_SOURCE, "demo-agent-302", refund.refund_id, 1)
    stop, heartbeat = threading.Event(), tmp_path / "heartbeat"
    beats_seen = []

    class SlowProvider(SimulatedPaymentProvider):
        def create_refund(self, *args):
            beats_seen.append(heartbeat.stat().st_mtime_ns if heartbeat.exists() else None)
            time.sleep(0.02)
            made = super().create_refund(*args)
            if self.create_calls == 2:
                stop.set()  # SIGTERM arrives while the second payment is being sent
            return made

    provider = SlowProvider()
    monkeypatch.setattr("resolvelane.worker.__main__.load_payment_provider", lambda: provider)
    monkeypatch.setattr("resolvelane.worker.__main__.load_case_store",
                        lambda settings: CaseStore(reopen(scratch_database)))
    run_worker(stop, Settings(database_url=scratch_database.url, service="worker"), heartbeat)

    assert provider.create_calls == 2  # the third payment is left for the next worker
    assert None not in beats_seen and beats_seen[1] > beats_seen[0]


def test_importing_a_simulator_leaves_the_process_logging_alone():
    """The worker imports payment_service for its HTTP client; its log lines must still name the worker."""
    import json
    import subprocess
    import sys

    code = ("import logging, sys\n"
            "from resolvelane.logs import configure_logging\n"
            "from resolvelane.settings import Settings\n"
            "configure_logging(Settings(service='worker'), stream=sys.stdout)\n"
            "from resolvelane.simulator import llm_sim, order_service, payment_service\n"
            "logging.getLogger('resolvelane.worker').info('after_import')\n")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=True)
    lines = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert [(line["service"], line["msg"]) for line in lines] == [("worker", "after_import")]


def test_a_restarted_order_sim_publishes_newer_seqs():
    """Nit 19: a restart does not reset seq to 1, so its events are not taken for stale ones."""
    from datetime import datetime, timedelta, timezone

    start = datetime(2027, 1, 1, tzinfo=timezone.utc)
    first = order_service.OrderSim(order_service.demo_snapshots(start), seq_base=order_service.seq_base(start))
    for stage in ("accepted", "picked_up", "delivered"):
        before = first.advance("demo-order-2205", stage)
    later = start + timedelta(seconds=1)
    restarted = order_service.OrderSim(order_service.demo_snapshots(later), seq_base=order_service.seq_base(later))
    assert restarted.snapshot("demo-order-2205")["seq"] > before["seq"]


def test_a_failed_publish_is_raised_not_ignored():
    class Refusing:
        def produce(self, topic, key, value, on_delivery):
            on_delivery("broker down", None)

        def flush(self, timeout):
            return 0

    publish = order_service.kafka_publisher("unused:9092", "orders", producer=Refusing())
    with pytest.raises(order_service.PublishFailed, match="broker down"):
        publish("demo-order-2205", b"{}")
