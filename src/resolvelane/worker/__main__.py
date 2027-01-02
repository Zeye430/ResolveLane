"""The worker process: sends approved refunds from the outbox, and runs the job queue (workflow
timers and events, screening, order commands and the P1 effect stubs; resolvelane.worker.jobs).

    python -m resolvelane.worker

Several workers can run at once (``scripts/scale.sh 2``). Each claims a due payment in a unit
of work holding the case's lock and moves its next attempt 60 s ahead before calling the
provider, so two workers never send the same payment at the same time, and a worker that dies
mid-payment leaves a claim that expires and is reconciled with the provider first.

Liveness: the worker touches a heartbeat file when it starts, after every payment, after every
job and after every pass; the container's health check fails when it is older than 30 s. A payment
takes at most about 10 s (a lookup and a send, 5 s each), and a job about as long, so a slow
provider or a pass of failing jobs does not make a working worker look dead.
A stop request (SIGTERM) is honoured between payments and between jobs. Jobs are claimed with
``SKIP LOCKED`` and leases, so several workers share the queue.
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


JOB_POLL_SECONDS = 0.5
JOB_ROUNDS = 10


def job_runner(cases, settings: Settings, after_each=None):
    """The job queue's handlers, wired to the simulators named in the settings. ``after_each``
    runs after every job (the heartbeat)."""
    from resolvelane.llm import load_llm_provider
    from resolvelane.orchestrator.classifier import LLMReasonTier, ReasonClassifier
    from resolvelane.orchestrator.stub_effects import HttpEffects, InMemoryEffects
    from resolvelane.services.workflow_turn import WorkflowDesk, workflow_orchestrator
    from resolvelane.simulator.order_service import HttpOrderService
    from resolvelane.worker.jobs import JobRunner

    orchestrator = workflow_orchestrator(cases)
    llm = load_llm_provider()
    classifier = ReasonClassifier(LLMReasonTier(llm.client, llm.model) if llm is not None else None)
    desk = WorkflowDesk(orchestrator, classifier)
    effects = HttpEffects(settings.payment_sim_url) if settings.payment_sim_url else InMemoryEffects()
    order_service = HttpOrderService(settings.order_sim_url) if settings.order_sim_url else None
    return JobRunner(orchestrator, effects=effects, order_service=order_service, screen=desk.screen,
                     after_each=after_each)


def run(stop: threading.Event, settings: Settings, heartbeat: Path = HEARTBEAT) -> None:
    cases = load_case_store(settings)
    jobs = job_runner(cases, settings, after_each=heartbeat.touch)   # a beat after every job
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
        next_payments = 0.0
        while not stop.is_set():
            if not paused and time.monotonic() >= next_payments:
                try:
                    send_due(cases, provider, stop=stop, after_each=heartbeat.touch)
                except Exception:
                    logger.exception("payment_dispatch_failed")
                next_payments = time.monotonic() + POLL_SECONDS
            try:
                for _ in range(JOB_ROUNDS):   # then payments get their turn
                    if stop.is_set() or not jobs.run_once():
                        break
                    heartbeat.touch()
            except Exception:
                logger.exception("job_pass_failed")
            heartbeat.touch()
            stop.wait(JOB_POLL_SECONDS)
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
