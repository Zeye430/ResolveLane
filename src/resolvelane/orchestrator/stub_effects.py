"""P1 STUB of the money path: how a decided remedy reaches the wallet or the payment provider.

P2 replaces all of this with remedies, the reservation ledger, ``wallet_commands`` and
``payment_commands`` with lease fencing, the provider contract and reconciliation both ways.
What P1 keeps, so the workflows are real end to end: the decision is written in the
transition's transaction (a ``remedy_effect`` job, once per request ID), a worker sends it later
with the request ID as the idempotency key, and only the service's answer moves the workflow:
``granted``/``succeeded`` → ``effect_confirmed``, ``rejected``/``refused`` → ``effect_refused``,
``pending`` → asked again later, nothing promised.
"""

from __future__ import annotations

import threading
from typing import Protocol

import httpx

from resolvelane.orchestrator.ports import RemedyRequest
from resolvelane.store.jobs import JobStore


class JobRemedies:
    """RemedyPort (P1 stub): one ``remedy_effect`` job per decided remedy."""

    def __init__(self, jobs: JobStore):
        self.jobs = jobs

    def issue(self, request: RemedyRequest) -> None:
        self.jobs.enqueue("remedy_effect", request.to_json(), dedup_key=f"remedy_effect:{request.request_id}")


class EffectService(Protocol):
    def execute(self, request: RemedyRequest) -> str:
        """``granted``, ``succeeded``, ``rejected``, ``refused`` or ``pending``."""


class InMemoryEffects:
    """The wallet stub and the payment stub in one process, for tests. Idempotent by request ID."""

    def __init__(self, answer: str | None = None):
        self._lock = threading.Lock()
        self.answer = answer            # None: credits are granted, refunds and voids succeed
        self.calls: list[RemedyRequest] = []
        self.done: dict[str, tuple[RemedyRequest, str]] = {}

    def execute(self, request: RemedyRequest) -> str:
        with self._lock:
            self.calls.append(request)
            if request.request_id in self.done and self.done[request.request_id][1] != "pending":
                return self.done[request.request_id][1]
            outcome = self.answer or ("granted" if request.rung == "credit" else "succeeded")
            self.done[request.request_id] = (request, outcome)
            return outcome

    def effects(self, rung: str | None = None) -> list[RemedyRequest]:
        """What took effect (one per request ID), optionally of one rung."""
        with self._lock:
            return [request for request, outcome in self.done.values()
                    if outcome in ("granted", "succeeded") and (rung is None or request.rung == rung)]


class HttpEffects:
    """The stubs served by payment-sim: ``POST /wallet/grants`` for credits (the wallet contract of
    Appendix A11, idempotent by key) and ``POST /stub/payment-effects`` for refunds and voids."""

    def __init__(self, base_url: str, timeout_s: float = 5.0, client: httpx.Client | None = None):
        self.client = client or httpx.Client(base_url=base_url, timeout=timeout_s)

    def execute(self, request: RemedyRequest) -> str:
        if request.rung == "credit":
            response = self.client.post("/wallet/grants", headers={"Idempotency-Key": request.request_id},
                                        json={"customer": request.customer_id, "amount_minor": request.amount_minor,
                                              "currency": request.currency, "reason_code": request.reason})
        else:
            response = self.client.post("/stub/payment-effects", headers={"Idempotency-Key": request.request_id},
                                        json={"operation": "void" if request.rung == "void" else "refund",
                                              "order_id": request.order_id, "amount_minor": request.amount_minor,
                                              "currency": request.currency})
        response.raise_for_status()
        return response.json()["status"]
