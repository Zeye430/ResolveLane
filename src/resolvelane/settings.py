"""Typed settings for the infrastructure the services share, read once from the environment.

Everything that says where a process connects (Postgres, Redis, Kafka, the simulators, Langfuse)
and how it logs lives here, so the store, the logs and the worker never read ``os.environ``
themselves. ``Settings.from_env`` is the only place that does; tests build ``Settings`` directly.

The v1 loaders of model providers, embeddings, skills and MCP still take an environment mapping
of their own; they move here when the model gateway replaces them (phase P5).
"""

from collections.abc import Mapping
import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DEFAULT_DATABASE_URL = "postgresql://resolvelane:resolvelane@localhost:5432/resolvelane"


def _flag(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if normalized in ("", "0", "false", "no", "off"):
        return False
    raise ValueError(f"expected true or false, got {value!r}")


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    environment: Literal["development", "test", "production"] = "development"
    service: str = "api"  # names the process in logs and traces: api, worker, migrate, ...

    # Postgres. ``database_scratch`` gives each store a private schema that is dropped when it
    # closes: the counterpart of v1's in-memory SQLite, for tests and evaluation runs only.
    database_url: str = DEFAULT_DATABASE_URL
    database_scratch: bool = False
    database_pool_min: int = Field(default=1, ge=0)
    database_pool_max: int = Field(default=10, ge=1)
    database_connect_timeout_s: float = Field(default=10.0, gt=0)
    # A migration waits at most this long for a lock (the migration advisory lock or a table lock
    # held by a long transaction), then fails instead of queuing (Appendix C7.4).
    migration_lock_timeout_s: float = Field(default=30.0, gt=0)
    # A unit of work waits at most this long for a case, receipt or order lock, then gives up
    # (503 with Retry-After), so waiters cannot hold every pooled connection.
    database_lock_timeout_s: float = Field(default=5.0, gt=0)
    # The server ends a pooled session that idles this long inside a transaction, releasing its locks.
    database_idle_in_transaction_timeout_s: float = Field(default=60.0, gt=0)

    redis_url: str = "redis://localhost:6379/0"
    kafka_bootstrap_servers: str = "localhost:9092"
    payment_sim_url: str = ""  # empty: the worker uses the in-process simulated provider
    # order-sim: the gap fetch and order commands (cancel, change). Empty: no gap fetch, and order
    # commands wait in the jobs queue.
    order_sim_url: str = ""
    order_sim_publishes: bool = False  # order-sim publishes snapshots to Kafka (compose sets it)
    # The Kafka consumer of order events (DESIGN §3.7). A rebuild runs a second group with
    # projection_version + 1 (Appendix A10.1).
    order_events_group: str = "resolvelane-support"
    projection_version: int = Field(default=1, ge=1)
    # The chat turn's workflow agent: "scripted" (the deterministic scripted model of P1) or "off".
    workflow_agent: Literal["off", "scripted"] = "off"

    # The API process sends approved refunds itself (v1) unless a separate worker does.
    api_dispatches_payments: bool = True
    # RESOLVELANE_PAYMENTS=paused, the kill switch: approved refunds wait in the outbox unsent.
    payments_paused: bool = False

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "text"] = "json"

    # Traces of chat turns go to Langfuse over OTLP when a host and both keys are set.
    langfuse_host: str = ""
    langfuse_public_key: str = ""
    langfuse_secret_key: str = Field(default="", repr=False)

    @field_validator("database_url")
    @classmethod
    def _postgres_only(cls, value: str) -> str:
        if not value.startswith(("postgresql://", "postgres://")):
            raise ValueError("RESOLVELANE_DATABASE_URL must be a postgresql:// URL")
        return value

    @property
    def tracing_enabled(self) -> bool:
        return bool(self.langfuse_host and self.langfuse_public_key and self.langfuse_secret_key)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None, **overrides) -> "Settings":
        environ = os.environ if environ is None else environ

        def text(name: str) -> str | None:
            value = environ.get(name, "").strip()
            return value or None

        values: dict = {}
        mapping = {
            "environment": "RESOLVELANE_ENVIRONMENT",
            "service": "RESOLVELANE_SERVICE",
            "database_url": "RESOLVELANE_DATABASE_URL",
            "database_pool_min": "RESOLVELANE_DATABASE_POOL_MIN",
            "database_pool_max": "RESOLVELANE_DATABASE_POOL_MAX",
            "database_connect_timeout_s": "RESOLVELANE_DATABASE_CONNECT_TIMEOUT_S",
            "migration_lock_timeout_s": "RESOLVELANE_MIGRATION_LOCK_TIMEOUT_S",
            "database_lock_timeout_s": "RESOLVELANE_DATABASE_LOCK_TIMEOUT_S",
            "database_idle_in_transaction_timeout_s": "RESOLVELANE_DATABASE_IDLE_IN_TRANSACTION_TIMEOUT_S",
            "redis_url": "RESOLVELANE_REDIS_URL",
            "kafka_bootstrap_servers": "RESOLVELANE_KAFKA_BOOTSTRAP_SERVERS",
            "payment_sim_url": "RESOLVELANE_PAYMENT_SIM_URL",
            "order_sim_url": "RESOLVELANE_ORDER_SIM_URL",
            "order_events_group": "RESOLVELANE_ORDER_EVENTS_GROUP",
            "projection_version": "RESOLVELANE_PROJECTION_VERSION",
            "workflow_agent": "RESOLVELANE_WORKFLOW_AGENT",
            "log_level": "RESOLVELANE_LOG_LEVEL",
            "log_format": "RESOLVELANE_LOG_FORMAT",
            "langfuse_host": "LANGFUSE_HOST",
            "langfuse_public_key": "LANGFUSE_PUBLIC_KEY",
            "langfuse_secret_key": "LANGFUSE_SECRET_KEY",
        }
        for field, name in mapping.items():
            if (value := text(name)) is not None:
                values[field] = value.upper() if field == "log_level" else value
        for field, name in (("database_scratch", "RESOLVELANE_DATABASE_SCRATCH"),
                            ("api_dispatches_payments", "RESOLVELANE_API_DISPATCHES_PAYMENTS"),
                            ("order_sim_publishes", "RESOLVELANE_ORDER_SIM_PUBLISHES")):
            if (value := text(name)) is not None:
                values[field] = _flag(value)
        if (value := text("RESOLVELANE_PAYMENTS")) is not None:
            values["payments_paused"] = value.lower() == "paused"
        return cls(**{**values, **overrides})
