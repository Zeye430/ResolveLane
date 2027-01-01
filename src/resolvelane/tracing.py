"""OpenTelemetry spans of HTTP requests, chat turns and model calls, exported to Langfuse.

Off unless LANGFUSE_HOST and the project keys are set: the OpenTelemetry API then hands out
no-op spans, so the code below costs nothing in tests. When on, spans go to Langfuse's OTLP
endpoint in batches, from a background thread; an export that fails is dropped and logged by
the SDK, and never fails a request.

The trace ID of a span is the trace ID of the logs written while it is open (``logs``), so the
log line of a reply and its trace in Langfuse share one ID. Span attributes carry IDs, codes
and token counts, never what the customer wrote (phase P7 adds redacted input and output).
"""

from __future__ import annotations

import base64
import logging

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.id_generator import RandomIdGenerator

from resolvelane.logs import current_trace_id
from resolvelane.settings import Settings

logger = logging.getLogger("resolvelane.tracing")

tracer = trace.get_tracer("resolvelane")
_provider: TracerProvider | None = None


class _LogTraceIds(RandomIdGenerator):
    """New root spans take the trace ID of the current log context, when there is one."""

    def generate_trace_id(self) -> int:
        value = current_trace_id()
        return int(value, 16) if value else super().generate_trace_id()


def configure_tracing(settings: Settings) -> bool:
    """Export spans to Langfuse if it is configured; returns whether tracing is on."""
    global _provider
    if not settings.tracing_enabled or _provider is not None:
        return _provider is not None
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    credentials = base64.b64encode(f"{settings.langfuse_public_key}:{settings.langfuse_secret_key}".encode()).decode()
    exporter = OTLPSpanExporter(endpoint=settings.langfuse_host.rstrip("/") + "/api/public/otel/v1/traces",
                                headers={"Authorization": f"Basic {credentials}"}, timeout=5)
    provider = TracerProvider(resource=Resource.create({"service.name": f"resolvelane-{settings.service}",
                                                        "deployment.environment": settings.environment}),
                              id_generator=_LogTraceIds())
    provider.add_span_processor(BatchSpanProcessor(exporter, schedule_delay_millis=1000))
    trace.set_tracer_provider(provider)
    _provider = provider
    logger.info("tracing_on exporter=langfuse host=%s", settings.langfuse_host)
    return True


def flush(timeout_ms: int = 5000) -> None:
    if _provider is not None:
        _provider.force_flush(timeout_ms)


def shutdown() -> None:
    global _provider
    if _provider is not None:
        _provider.shutdown()
        _provider = None


class TraceMiddleware:
    """ASGI middleware: each HTTP request runs under one trace ID, in its logs and in the
    ``X-Trace-ID`` response header.

    FastAPI makes the HTTP server span itself when OpenTelemetry is on (its native telemetry,
    which also continues a caller's ``traceparent``), so the request's logs take that span's
    trace ID. With tracing off, the ID comes from a valid ``traceparent`` or is new.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        from resolvelane.logs import TRACE_HEADER, trace_context, trace_id_from_traceparent

        span_context = trace.get_current_span().get_span_context()
        if span_context.is_valid:
            trace_id = format(span_context.trace_id, "032x")
        else:
            headers = dict((key.decode("latin-1").lower(), value.decode("latin-1"))
                           for key, value in scope.get("headers", ()))
            trace_id = trace_id_from_traceparent(headers.get("traceparent"))
        with trace_context(trace_id) as trace_id:
            async def send_with_trace_id(message):
                if message["type"] == "http.response.start":
                    message = {**message, "headers": [*message.get("headers", ()),
                                                      (TRACE_HEADER.lower().encode(), trace_id.encode())]}
                await send(message)

            await self.app(scope, receive, send_with_trace_id)
