"""The P1 end-to-end test against the compose stack (Appendix D: test_missing_items_fixture_end_to_end).

    python3 scripts/compose_p1_e2e.py

The DESIGN §4.2 fixture, through the real services: order-sim publishes a delivered order with a
packing exception to Kafka, the consumer projects it, the customer writes through the web
container and submits the form, the worker runs the effect against payment-sim's wallet stub.
Passes when the workflow reaches remedy_issued through remedy_pending and the wallet holds exactly
one new credit for it. Standard library only; a fresh order ID per run, so it can run repeatedly.
"""

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone

WEB = os.environ.get("SMOKE_WEB", "http://127.0.0.1:8080")
ORDER_SIM = os.environ.get("SMOKE_ORDER_SIM", "http://127.0.0.1:8001")
PAYMENT_SIM = os.environ.get("SMOKE_PAYMENT_SIM", "http://127.0.0.1:8002")
CUSTOMER = "demo-customer-102"
TOKEN = os.environ.get("SMOKE_CUSTOMER_102_TOKEN", "local-dev-token-customer-102-xyz")


def call(method, url, body=None, token=None, expect=(200,)):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = json.dumps(body).encode() if body is not None else None
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data, headers, method=method), timeout=15) as response:
            status, payload = response.status, json.loads(response.read() or b"null")
    except urllib.error.HTTPError as error:
        status, payload = error.code, json.loads(error.read() or b"null")
    if status not in expect:
        raise SystemExit(f"FAIL {method} {url}: {status} {payload}")
    return status, payload


def wait_for(what, check, timeout_s=60):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(1)
    raise SystemExit(f"FAIL {what}: not within {timeout_s} s")


def fixture_snapshot(order_id):
    now = datetime.now(timezone.utc)
    placed = now - timedelta(minutes=80)
    at = lambda minutes: (placed + timedelta(minutes=minutes)).isoformat()
    items = [{"item_id": "burger", "name": "Burger", "quantity": 1, "unit_price_minor": 650},
             {"item_id": "fries", "name": "Fries", "quantity": 1, "unit_price_minor": 350}]
    return {"schema": "order-snapshot/1", "order_id": order_id, "seq": 1, "source_ts": now.isoformat(),
            "stage": "delivered", "customer_id": CUSTOMER, "merchant_id": "demo-merchant-201", "currency": "USD",
            "items": items, "total_minor": 1000, "estimated_delivery_at": at(45),
            "timeline": [{"stage": "placed", "at": at(0)}, {"stage": "accepted", "at": at(5)},
                         {"stage": "picked_up", "at": at(25)}, {"stage": "delivered", "at": at(40)}],
            "payment": {"state": "captured", "amount_minor": 1000},
            "packing_exceptions": [{"item_id": "burger", "short_qty": 1}], "command_id": None}


def transitions(case_id):
    query = ("SELECT from_state || '>' || to_state FROM workflow_transitions WHERE case_id = '%s' "
             "AND reason = 'missing_items' ORDER BY version" % case_id.replace("'", ""))
    output = subprocess.run(["docker", "compose", "exec", "-T", "postgres", "psql", "-U", "resolvelane", "-d",
                             "resolvelane", "-At", "-c", query], capture_output=True, text=True, check=True).stdout
    return [line for line in output.splitlines() if line]


def main():
    order_id = f"e2e-order-{uuid.uuid4().hex[:10]}"
    grants_before = {grant["key"] for grant in call("GET", f"{PAYMENT_SIM}/wallet/grants")[1]}
    call("POST", f"{ORDER_SIM}/sim/orders", fixture_snapshot(order_id))
    print(f"ok   order-sim published {order_id}")

    _, turn = call("POST", f"{WEB}/api/v1/chat", {"message": "my burger wasn't in the bag", "order_id": order_id,
                                                  "reason": "missing_items"}, TOKEN)
    case_id = turn["case_id"]
    base = f"{WEB}/api/v1/cases/{case_id}/workflows"

    def identified():
        [workflow] = call("GET", base, token=TOKEN)[1]["workflows"]
        if workflow["state"] == "identify_order":
            # The consumer may not have projected the order yet when the turn ran; pick it now.
            status, workflow = call("POST", f"{base}/missing_items/{workflow['instance']}/order",
                                    {"order_id": order_id}, TOKEN, expect=(200, 404))
            if status == 404:
                return None
        return workflow if workflow["state"] == "collect_items" else None

    workflow = wait_for("the order projected and identified", identified)
    print(f"ok   case {case_id}: missing_items in collect_items, first reply {turn['reply']!r}")

    _, after = call("POST", f"{base}/missing_items/{workflow['instance']}/form",
                    {"form_id": str(uuid.uuid4()), "items": [{"item_id": "burger", "quantity": 1}]}, TOKEN)
    print(f"ok   form submitted: {after['state']}")

    def issued():
        [current] = call("GET", base, token=TOKEN)[1]["workflows"]
        return current if current["state"] == "remedy_issued" else None

    wait_for("remedy_issued", issued)
    path = transitions(case_id)
    if "evidence_check>remedy_pending" not in path or path[-1] != "remedy_pending>remedy_issued":
        raise SystemExit(f"FAIL the path did not go through remedy_pending: {path}")
    print(f"ok   path {' -> '.join(path)}")

    new = [grant for grant in call("GET", f"{PAYMENT_SIM}/wallet/grants")[1] if grant["key"] not in grants_before
           and grant["customer"] == CUSTOMER]
    if [(grant["amount_minor"], grant["currency"]) for grant in new] != [(650, "USD")]:
        raise SystemExit(f"FAIL expected one new 650 credit at the wallet stub, found {new}")
    print("ok   one credit of 650 at the wallet stub")
    print("PASS test_missing_items_fixture_end_to_end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
