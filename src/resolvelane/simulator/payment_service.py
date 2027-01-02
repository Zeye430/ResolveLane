"""payment-sim: the simulated payment provider as an HTTP service, and the client the worker uses.

    uvicorn --factory resolvelane.simulator.payment_service:serve --port 8000

One provider for every worker process, so a refund sent by one worker is found by another
(``find_refund``), as with a real provider. State is in memory: a restart forgets refunds.
The durable provider contract (``not_after``, ``find_operation``, restart dedup) comes in P2.
"""

from __future__ import annotations

import httpx
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from resolvelane.simulator.payment_provider import (ProviderKeyMismatch, ProviderRefund, ProviderTimeout,
                                                    ProviderUnavailable, load_payment_provider)


class RefundRequest(BaseModel):
    idempotency_key: str
    amount_minor: int
    currency: str
    reference: str


class WalletGrant(BaseModel):
    customer: str
    amount_minor: int
    currency: str
    reason_code: str = ""


class PaymentEffect(BaseModel):
    operation: str  # refund or void
    order_id: str
    amount_minor: int
    currency: str


class RefundView(BaseModel):
    provider_refund_id: str
    idempotency_key: str
    amount_minor: int
    currency: str
    reference: str
    succeeded: bool
    failure_reason: str = ""


def create_service() -> FastAPI:
    provider = load_payment_provider()
    service = FastAPI(title="payment-sim")

    @service.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @service.post("/refunds", response_model=RefundView)
    def create_refund(body: RefundRequest) -> RefundView:
        try:
            refund = provider.create_refund(body.idempotency_key, body.amount_minor, body.currency, body.reference)
        except ProviderKeyMismatch:
            raise HTTPException(409, "idempotency key used for a different refund") from None
        except ProviderUnavailable:
            raise HTTPException(503, "unavailable") from None
        except ProviderTimeout:
            raise HTTPException(504, "timeout") from None  # the refund may have been made
        return RefundView(**vars(refund))

    @service.get("/refunds/{idempotency_key}", response_model=RefundView)
    def find_refund(idempotency_key: str) -> RefundView:
        refund = provider.find_refund(idempotency_key)
        if refund is None:
            raise HTTPException(404, "no refund with this key")
        return RefundView(**vars(refund))

    # --- P1 STUBS of P2's contracts: the wallet's grants and the provider's refunds and voids. P2
    # replaces them with the durable provider contract (not_after, find_operation, restart dedup).
    wallet: dict[str, dict] = {}
    payment_effects: dict[str, dict] = {}

    @service.post("/wallet/grants")
    def grant(body: WalletGrant, idempotency_key: str = Header(alias="Idempotency-Key")) -> dict:
        stored = wallet.setdefault(idempotency_key, {**body.model_dump(), "key": idempotency_key, "status": "granted"})
        if {key: stored[key] for key in ("customer", "amount_minor", "currency")} != \
                {key: getattr(body, key) for key in ("customer", "amount_minor", "currency")}:
            raise HTTPException(409, "idempotency key used for a different grant")
        return stored

    @service.get("/wallet/grants")
    def grants() -> list[dict]:
        return list(wallet.values())

    @service.post("/stub/payment-effects")
    def payment_effect(body: PaymentEffect, idempotency_key: str = Header(alias="Idempotency-Key")) -> dict:
        return payment_effects.setdefault(idempotency_key, {**body.model_dump(), "key": idempotency_key,
                                                            "status": "succeeded"})

    @service.get("/stub/payment-effects")
    def list_payment_effects() -> list[dict]:
        return list(payment_effects.values())

    return service


class HttpPaymentProvider:
    """The PaymentProvider the worker uses against payment-sim. Any error other than a definite
    answer is raised, and the dispatcher treats it as an unknown outcome."""

    def __init__(self, base_url: str, timeout_s: float = 5.0, client: httpx.Client | None = None):
        self._client = client or httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s)

    def create_refund(self, idempotency_key: str, amount_minor: int, currency: str,
                      reference: str) -> ProviderRefund:
        response = self._client.post("/refunds", json={"idempotency_key": idempotency_key,
                                                       "amount_minor": amount_minor, "currency": currency,
                                                       "reference": reference})
        if response.status_code == 409:
            raise ProviderKeyMismatch(idempotency_key)
        if response.status_code == 503:
            raise ProviderUnavailable("payment provider unavailable")
        if response.status_code == 504:
            raise ProviderTimeout("payment provider timed out")
        response.raise_for_status()
        return ProviderRefund(**response.json())

    def find_refund(self, idempotency_key: str) -> ProviderRefund | None:
        response = self._client.get(f"/refunds/{idempotency_key}")
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return ProviderRefund(**response.json())

    def close(self) -> None:
        self._client.close()


def serve() -> FastAPI:
    """The service with this process's logging set up, for uvicorn --factory. A factory rather than
    a module-level app, so importing this module (the worker does, for the client) changes nothing."""
    from resolvelane.logs import configure_logging
    from resolvelane.settings import Settings

    configure_logging(Settings.from_env(service="payment-sim"))
    return create_service()

