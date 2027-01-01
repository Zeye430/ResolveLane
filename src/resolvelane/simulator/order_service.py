"""order-sim: the fixture orders over HTTP.

    uvicorn resolvelane.simulator.order_service:app --port 8000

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


def _serve() -> FastAPI:
    from resolvelane.logs import configure_logging
    from resolvelane.settings import Settings

    configure_logging(Settings.from_env(service="order-sim"))
    return create_service()


app = _serve()
