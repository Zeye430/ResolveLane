"""JSON logs with a trace ID, one object per line.

Every record carries the trace ID of the work it belongs to: an HTTP request (taken from the
caller's W3C ``traceparent`` header when it has a valid one, so a trace continues across
services, otherwise new), or one unit of background work such as a payment attempt. The same ID
is the OpenTelemetry trace ID of the request's spans, so a log line leads to its trace in
Langfuse, and it is returned to the caller in ``X-Trace-ID``.

Records hold the message and the context fields, never request bodies: the application's log
messages name IDs and codes, not what customers wrote.
"""

from __future__ import annotations

import json
import logging
import re
import secrets
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone

from resolvelane.settings import Settings

TRACE_HEADER = "X-Trace-ID"
_TRACEPARENT = re.compile(r"^[0-9a-f]{2}-([0-9a-f]{32})-([0-9a-f]{16})-[0-9a-f]{2}$")

_trace_id: ContextVar[str | None] = ContextVar("resolvelane_trace_id", default=None)
_service = "resolvelane"

# Attributes every LogRecord has; anything else was passed with ``extra=`` and is logged.
_STANDARD = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {"message", "asctime", "taskName"}


def new_trace_id() -> str:
    while True:
        value = secrets.token_hex(16)
        if value != "0" * 32:
            return value


def trace_id_from_traceparent(header: str | None) -> str | None:
    """The trace ID of a valid W3C traceparent header, else None."""
    match = _TRACEPARENT.match((header or "").strip().lower())
    if match is None or match.group(1) == "0" * 32 or match.group(2) == "0" * 16:
        return None
    return match.group(1)


def current_trace_id() -> str | None:
    return _trace_id.get()


@contextmanager
def trace_context(trace_id: str | None = None) -> Iterator[str]:
    """Run the block under a trace ID (a new one unless given); log records inside carry it."""
    value = trace_id or new_trace_id()
    token = _trace_id.set(value)
    try:
        yield value
    finally:
        _trace_id.reset(token)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "service": _service,
            "trace_id": current_trace_id(),
            "msg": record.getMessage(),
        }
        for key, value in vars(record).items():
            if key not in _STANDARD and key not in entry:
                entry[key] = value
        if record.exc_info:
            entry["exc_type"] = record.exc_info[0].__name__ if record.exc_info[0] else None
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        trace = current_trace_id()
        line = f"{record.levelname}:     {record.name} {record.getMessage()}"
        return f"{line} trace_id={trace}" if trace else line


def configure_logging(settings: Settings, stream=None) -> logging.Handler:
    """Send ResolveLane's and uvicorn's records to one handler in the configured format."""
    global _service
    _service = settings.service
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(JsonFormatter() if settings.log_format == "json" else TextFormatter())
    handler.set_name("resolvelane")
    # "resolvelane" keeps propagating (the root logger has no handler under uvicorn, and pytest's
    # caplog listens there); uvicorn's own loggers are redirected to the same handler.
    logging.getLogger("resolvelane").handlers = [handler]
    uvicorn = logging.getLogger("uvicorn")
    uvicorn.handlers, uvicorn.propagate = [handler], False
    for name in ("uvicorn.error", "uvicorn.access"):
        logging.getLogger(name).handlers, logging.getLogger(name).propagate = [], True
    logging.getLogger("resolvelane").setLevel(settings.log_level)
    return handler
