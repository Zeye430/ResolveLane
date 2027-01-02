"""The P0 compose smoke test (Appendix D): run after `docker compose up --wait`.

    python3 scripts/compose_smoke.py [--expect-api 2]

Checks that every service is up and healthy, sends one chat turn through the web container,
and waits until that turn appears in Langfuse (by its X-Trace-ID) and on the Grafana panel
"Chat turns answered". Standard library only; exits non-zero on the first failure.
"""

import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

WEB = os.environ.get("SMOKE_WEB", "http://127.0.0.1:8080")
LANGFUSE = os.environ.get("SMOKE_LANGFUSE", "http://127.0.0.1:3000")
GRAFANA = os.environ.get("SMOKE_GRAFANA", "http://127.0.0.1:3001")
CUSTOMER_TOKEN = os.environ.get("SMOKE_CUSTOMER_TOKEN", "local-dev-token-customer-101-xyz")
LANGFUSE_KEYS = (os.environ.get("LANGFUSE_PUBLIC_KEY", "pk-lf-resolvelane-local"),
                 os.environ.get("LANGFUSE_SECRET_KEY", "sk-lf-resolvelane-local"))
GRAFANA_LOGIN = ("admin", os.environ.get("RESOLVELANE_GRAFANA_PASSWORD", "resolvelane-local"))
LONG_RUNNING = ("postgres", "redis", "kafka", "order-sim", "payment-sim", "llm-sim", "api", "worker", "consumer", "web",
                "prometheus", "grafana", "clickhouse", "minio", "langfuse-worker", "langfuse-web")
ONE_SHOT = ("migrate", "minio-init")
NO_HEALTHCHECK = ("minio",)


def request(method, url, body=None, headers=None, auth=None):
    headers = dict(headers or {})
    if auth:
        headers["Authorization"] = "Basic " + base64.b64encode(f"{auth[0]}:{auth[1]}".encode()).decode()
    data = json.dumps(body).encode() if body is not None else None
    if data is not None:
        headers["Content-Type"] = "application/json"
    with urllib.request.urlopen(urllib.request.Request(url, data, headers, method=method), timeout=15) as response:
        return response.status, dict(response.headers), json.loads(response.read() or b"null")


def wait_for(what, check, timeout_s=90):
    deadline, last = time.monotonic() + timeout_s, None
    while time.monotonic() < deadline:
        try:
            result = check()
            if result:
                return result
        except (urllib.error.URLError, OSError, ValueError, KeyError) as error:
            last = error
        time.sleep(2)
    raise SystemExit(f"FAIL {what} (last error: {last})")


def services(expect_api):
    output = subprocess.run(["docker", "compose", "ps", "--all", "--format", "json"], capture_output=True,
                            text=True, check=True).stdout
    rows = [json.loads(line) for line in output.splitlines() if line.strip()]
    if len(rows) == 1 and isinstance(rows[0], list):
        rows = rows[0]
    by_service = {}
    for row in rows:
        by_service.setdefault(row["Service"], []).append(row)
    problems = []
    for name in LONG_RUNNING:
        containers = by_service.get(name, [])
        expected = expect_api if name in ("api", "worker", "consumer") else 1
        ok = [c for c in containers if c["State"] == "running"
              and (name in NO_HEALTHCHECK or c.get("Health") == "healthy")]
        if len(ok) != expected:
            problems.append(f"{name}: {len(ok)} of {expected} running and healthy")
    for name in ONE_SHOT:
        containers = by_service.get(name, [])
        if not containers or any(c["State"] != "exited" or c.get("ExitCode") != 0 for c in containers):
            problems.append(f"{name}: did not exit 0")
    if problems:
        raise SystemExit("FAIL services: " + "; ".join(problems))
    print(f"ok   services: {len(LONG_RUNNING)} up and healthy ({expect_api} api, {expect_api} worker, {expect_api} consumer), "
          f"{len(ONE_SHOT)} one-shot exited 0")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expect-api", type=int, default=1, help="API, worker and consumer containers expected")
    args = parser.parse_args()
    services(args.expect_api)

    status, headers, turn = request("POST", f"{WEB}/api/v1/chat",
                                    {"message": "One of my wraps is missing.", "order_id": "demo-order-1001"},
                                    {"Authorization": f"Bearer {CUSTOMER_TOKEN}",
                                     "Idempotency-Key": f"smoke-{uuid.uuid4().hex}"})
    trace_id = {key.lower(): value for key, value in headers.items()}["x-trace-id"]
    print(f"ok   chat turn: {status}, case {turn['case_id']}, trace {trace_id}")

    def in_langfuse():
        _, _, trace = request("GET", f"{LANGFUSE}/api/public/traces/{trace_id}", auth=LANGFUSE_KEYS)
        names = {observation["name"] for observation in trace.get("observations", [])}
        return names if "chat_turn" in names else None
    names = wait_for("the chat turn in Langfuse", in_langfuse)
    print(f"ok   Langfuse: trace {trace_id} with {len(names)} observations, including chat_turn")

    _, _, dashboard = request("GET", f"{GRAFANA}/api/dashboards/uid/resolvelane", auth=GRAFANA_LOGIN)
    panel = next(p for p in dashboard["dashboard"]["panels"] if p["title"].startswith("Chat turns answered"))
    expression = panel["targets"][0]["expr"]

    def on_the_panel():
        _, _, result = request("POST", f"{GRAFANA}/api/ds/query",
                               {"from": "now-5m", "to": "now", "queries": [
                                   {"refId": "A", "datasource": {"type": "prometheus", "uid": "prometheus"},
                                    "expr": expression, "instant": True}]}, auth=GRAFANA_LOGIN)
        frame = result["results"]["A"]["frames"][0]
        value = frame["data"]["values"][-1][-1]
        return value if value and value >= 1 else None
    value = wait_for("the chat turn on the Grafana panel", on_the_panel)
    print(f"ok   Grafana: panel '{panel['title']}' = {value:g} ({expression})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
