"""order-sim: the fixture orders over HTTP.

    uvicorn --factory resolvelane.simulator.order_service:serve --port 8000

In P0 it serves the same fixtures the API reads in process. Phase P1 makes it the source of
order events: snapshots to Kafka, and the gap fetch the consumer calls.
"""

from fastapi import FastAPI, HTTPException

from resolvelane.schemas import CustomerOrderView
from resolvelane.simulator.fixtures import ORDERS
from resolvelane.simulator.order_source import InMemoryOrderSource


def create_service() -> FastAPI:
    orders = InMemoryOrderSource(ORDERS)
    service = FastAPI(title="order-sim")

    @service.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @service.get("/orders/{order_id}", response_model=CustomerOrderView)
    def get_order(order_id: str) -> CustomerOrderView:
        order = orders.get(order_id)
        if order is None:
            raise HTTPException(404, "no such order")
        return CustomerOrderView.model_validate(order)

    @service.get("/customers/{customer_id}/orders", response_model=list[CustomerOrderView])
    def customer_orders(customer_id: str) -> list[CustomerOrderView]:
        return [CustomerOrderView.model_validate(order) for order in orders.for_customer(customer_id)]

    return service


def serve() -> FastAPI:
    """The service with this process's logging set up, for uvicorn --factory. A factory rather than
    a module-level app, so importing this module (the worker does, for the client) changes nothing."""
    from resolvelane.logs import configure_logging
    from resolvelane.settings import Settings

    configure_logging(Settings.from_env(service="order-sim"))
    return create_service()

