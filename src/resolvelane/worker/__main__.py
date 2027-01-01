"""The worker process: sends approved refunds from the outbox.

    python -m resolvelane.worker

Several workers can run at once (``scripts/scale.sh 2``). Each claims a due payment in a unit
of work holding the case's lock and moves its next attempt 60 s ahead before calling the
provider, so two workers never send the same payment at the same time, and a worker that dies
mid-payment leaves a claim that expires and is reconciled with the provider first.

Liveness: the worker touches a heartbeat file when it starts, after every payment and after every
pass; the container's health check fails when it is older than 30 s. A payment takes at most about
10 s (a lookup and a send, 5 s each), so a slow provider does not make a working worker look dead.
A stop request (SIGTERM) is honoured between payments.
"""

from __future__ import annotations

import logging
import signal
import sys
import threading
import time
from pathlib import Path

from resolvelane.logs import configure_logging
from resolvelane.payments import POLL_SECONDS, send_due
from resolvelane.settings import Settings
from resolvelane.simulator.payment_provider import load_payment_provider
from resolvelane.store import load_case_store

logger = logging.getLogger("resolvelane.worker")

HEARTBEAT = Path("/tmp/resolvelane-worker.heartbeat")


def run(stop: threading.Event, settings: Settings, heartbeat: Path = HEARTBEAT) -> None:
    cases = load_case_store(settings)
    if settings.payment_sim_url:
        from resolvelane.simulator.payment_service import HttpPaymentProvider
        provider = HttpPaymentProvider(settings.payment_sim_url)
    else:
        provider = load_payment_provider()
    paused = settings.payments_paused
    logger.info("worker_started payments=%s provider=%s", "paused" if paused else "on",
                settings.payment_sim_url or "in-process")
    try:
        heartbeat.touch()
        while not stop.is_set():
            if not paused:
                try:
                    send_due(cases, provider, stop=stop, after_each=heartbeat.touch)
                except Exception:
                    logger.exception("payment_dispatch_failed")
            heartbeat.touch()
            stop.wait(POLL_SECONDS)
    finally:
        cases.close()
        logger.info("worker_stopped")


def main() -> int:
    settings = Settings.from_env(service="worker")
    configure_logging(settings)
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())
    started = time.monotonic()
    run(stop, settings)
    logger.info("worker_exit ran_s=%.0f", time.monotonic() - started)
    return 0


if __name__ == "__main__":
    sys.exit(main())
