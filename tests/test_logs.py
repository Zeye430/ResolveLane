"""JSON logs with a trace ID, settings, and the spans sent to Langfuse."""

import asyncio
import io
import json
import logging

import httpx
import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from resolvelane import tracing
from resolvelane.access import TokenRegistry
from resolvelane.api import create_app
from resolvelane.logs import (JsonFormatter, configure_logging, current_trace_id, trace_context,
                              trace_id_from_traceparent)
from resolvelane.payments import send_due
from resolvelane.refunds import RefundProposal
from resolvelane.services import support_desk
from resolvelane.settings import Settings
from resolvelane.simulator.fixtures import ORDERS
from resolvelane.simulator.order_source import InMemoryOrderSource
from resolvelane.simulator.payment_provider import SimulatedPaymentProvider
from resolvelane.store import CaseStore

TOKEN = "test-token-demo-customer-101-xxxxxxxx"
TOKENS = {TOKEN: {"subject_id": "demo-customer-101", "role": "customer"}}
TRACEPARENT = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"

# One span exporter for this process (OpenTelemetry allows one global provider); spans of every
# test land here, and each test clears it first.
SPANS = InMemorySpanExporter()
_provider = TracerProvider(id_generator=tracing._LogTraceIds())
_provider.add_span_processor(SimpleSpanProcessor(SPANS))
trace.set_tracer_provider(_provider)


class Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.setFormatter(JsonFormatter())
        self.lines: list[dict] = []

    def emit(self, record):
        self.lines.append(json.loads(self.format(record)))


@pytest.fixture
def captured():
    handler = Capture()
    logger = logging.getLogger("resolvelane")
    logger.addHandler(handler)
    previous = logger.level
    logger.setLevel(logging.INFO)
    yield handler.lines
    logger.removeHandler(handler)
    logger.setLevel(previous)


def post_chat(app, message, headers=None):
    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            return await client.post("/api/v1/chat", json={"message": message, "order_id": "demo-order-1001"},
                                     headers={"Authorization": f"Bearer {TOKEN}", **(headers or {})})
    return asyncio.run(go())


# --- the log line -------------------------------------------------------------------------------

def test_a_log_line_is_one_json_object_with_the_trace_id():
    stream = io.StringIO()
    handler = configure_logging(Settings(service="worker"), stream=stream)
    try:
        with trace_context("0af7651916cd43dd8448eb211c80319c"):
            logging.getLogger("resolvelane.test").info("payment case=%s status=%s", "case-1", "pending",
                                                       extra={"attempt": 2})
    finally:
        logging.getLogger("resolvelane").removeHandler(handler)
    entry = json.loads(stream.getvalue().strip())
    assert entry["msg"] == "payment case=case-1 status=pending" and entry["attempt"] == 2
    assert (entry["level"], entry["logger"], entry["service"]) == ("INFO", "resolvelane.test", "worker")
    assert entry["trace_id"] == "0af7651916cd43dd8448eb211c80319c" and entry["ts"].endswith("+00:00")


def test_traceparent_is_checked():
    assert trace_id_from_traceparent(TRACEPARENT) == "4bf92f3577b34da6a3ce929d0e0e4736"
    for bad in (None, "", "garbage", "00-" + "0" * 32 + "-00f067aa0ba902b7-01", TRACEPARENT[:-3]):
        assert trace_id_from_traceparent(bad) is None


# --- over HTTP ----------------------------------------------------------------------------------

def test_a_request_logs_under_one_trace_id_and_returns_it(captured):
    app = create_app(TokenRegistry(TOKENS))
    response = post_chat(app, "Where is my order? My card ends 4242.")
    trace_id = response.headers["X-Trace-ID"]
    assert response.status_code == 200 and len(trace_id) == 32
    during = [line for line in captured if line["trace_id"] == trace_id]
    assert {line["logger"] for line in during} >= {"resolvelane.support"}
    assert all(line["trace_id"] in (trace_id, None) for line in captured)
    # Log lines name IDs and codes, never what the customer wrote.
    assert not any("4242" in json.dumps(line) for line in captured)
    assert current_trace_id() is None  # nothing leaks out of the request


def test_a_caller_traceparent_continues_its_trace():
    app = create_app(TokenRegistry(TOKENS))
    assert post_chat(app, "Where is my order?", {"traceparent": TRACEPARENT}).headers["X-Trace-ID"] == \
        "4bf92f3577b34da6a3ce929d0e0e4736"
    first = post_chat(app, "Where is my order?", {"traceparent": "not-a-traceparent"}).headers["X-Trace-ID"]
    second = post_chat(app, "Where is my order?").headers["X-Trace-ID"]
    assert first != second and len(first) == len(second) == 32


def test_each_payment_attempt_has_a_trace_id_of_its_own(captured):
    store, orders = CaseStore(), InMemoryOrderSource(ORDERS)
    ids = []
    for _ in range(2):
        case = store.new_case("demo-customer-101")
        case.order_id = "demo-order-1001"
        store.commit(case)
        refund = support_desk.propose_refund(store, orders, "demo-agent-301", case.case_id,
                                             RefundProposal((("item-1", 1),), False, "Missing"))
        support_desk.approve_refund(store, orders, "demo-agent-302", refund.refund_id, 1)
    send_due(store, SimulatedPaymentProvider())
    ids = [line["trace_id"] for line in captured if line["logger"] == "resolvelane.payments"]
    assert len(ids) == 2 and None not in ids and ids[0] != ids[1]


# --- spans --------------------------------------------------------------------------------------

def test_a_chat_turn_is_one_trace_with_the_logs_trace_id():
    SPANS.clear()
    response = post_chat(create_app(TokenRegistry(TOKENS)), "Where is my order?")
    trace_id = response.headers["X-Trace-ID"]
    finished = SPANS.get_finished_spans()
    assert {format(span.context.trace_id, "032x") for span in finished} == {trace_id}
    server = [span for span in finished if span.kind is trace.SpanKind.SERVER]
    turn = next(span for span in finished if span.name == "chat_turn")
    assert len(server) == 1 and server[0].attributes.get("http.route") == "/api/v1/chat"
    assert turn.attributes["resolvelane.case_id"] == response.json()["case_id"]
    assert turn.attributes["resolvelane.reply_source"] == "rules"
    # The turn is inside the request's trace, under its server span.
    ancestors, span_ids = set(), {span.context.span_id: span for span in finished}
    node = turn
    while node.parent is not None and node.parent.span_id in span_ids:
        node = span_ids[node.parent.span_id]
        ancestors.add(node.context.span_id)
    assert server[0].context.span_id in ancestors


def test_tracing_is_off_without_langfuse_settings():
    assert not Settings().tracing_enabled
    assert not tracing.configure_tracing(Settings())
    assert Settings(langfuse_host="http://langfuse:3000", langfuse_public_key="pk",
                    langfuse_secret_key="sk").tracing_enabled


# --- settings -----------------------------------------------------------------------------------

def test_settings_come_from_the_environment():
    settings = Settings.from_env({"RESOLVELANE_DATABASE_URL": "postgresql://u:p@db:5432/x",
                                  "RESOLVELANE_DATABASE_POOL_MAX": "4", "RESOLVELANE_LOG_LEVEL": "debug",
                                  "RESOLVELANE_API_DISPATCHES_PAYMENTS": "false", "RESOLVELANE_PAYMENTS": "paused",
                                  "RESOLVELANE_SERVICE": "worker"})
    assert (settings.database_url, settings.database_pool_max, settings.log_level, settings.service) == \
        ("postgresql://u:p@db:5432/x", 4, "DEBUG", "worker")
    assert not settings.api_dispatches_payments and settings.payments_paused
    assert Settings.from_env({}).migration_lock_timeout_s == 30.0


@pytest.mark.parametrize("name,value", [("RESOLVELANE_DATABASE_POOL_MAX", "0"),
                                        ("RESOLVELANE_LOG_FORMAT", "xml"),
                                        ("RESOLVELANE_API_DISPATCHES_PAYMENTS", "maybe"),
                                        ("RESOLVELANE_ENVIRONMENT", "staging")])
def test_invalid_settings_stop_start_up(name, value):
    with pytest.raises(ValueError):
        Settings.from_env({name: value})


def test_the_langfuse_secret_is_not_in_the_settings_repr():
    assert "sk-secret" not in repr(Settings(langfuse_secret_key="sk-secret"))


def test_without_a_server_span_the_trace_id_comes_from_traceparent_or_is_new():
    seen = []

    async def endpoint(scope, receive, send):
        seen.append(current_trace_id())
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    app = tracing.TraceMiddleware(endpoint)

    async def get(headers):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            return await client.get("/", headers=headers)
    continued = asyncio.run(get({"traceparent": TRACEPARENT}))
    new = asyncio.run(get({}))
    assert continued.headers["X-Trace-ID"] == seen[0] == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert new.headers["X-Trace-ID"] == seen[1] and len(seen[1]) == 32 and seen[1] != seen[0]
