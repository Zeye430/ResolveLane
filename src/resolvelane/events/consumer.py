"""The order-events consumer (DESIGN §3.7, Appendix A10.1).

    python -m resolvelane.events.consumer

Reads ``order-events`` in one consumer group and, for each record:

1. validates it (``parse_snapshot``). A malformed record is poison: it is written to
   ``order-events.dlq`` (``acks=all``, flushed and confirmed) **before** its offset is committed,
   and the partition moves on;
2. applies it (``Projector``): the projection, packing exceptions, a gap fetch from the order
   service when needed, and one ``workflow_event`` job per open workflow, in one transaction;
3. commits the offset only after the database commit.

A database or network fault is not the record's fault: the partition is **paused** and rewound to
the record, with a growing backoff, and resumed later; nothing healthy is dead-lettered. The
Redis copy of the projection (``os:{order_id}``) is P5's; this consumer writes Postgres only.
"""

from __future__ import annotations

import logging
import signal
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from confluent_kafka import Consumer, KafkaError, KafkaException, Message, Producer, TopicPartition

from resolvelane import metrics
from resolvelane.events.order_events import DLQ_TOPIC, TOPIC, MalformedEvent, Projector, parse_snapshot
from resolvelane.store import DATA_ERRORS, TRANSIENT_ERRORS, CaseStore

logger = logging.getLogger("resolvelane.consumer")

HEARTBEAT = Path("/tmp/resolvelane-consumer.heartbeat")
BACKOFF_S = (1, 2, 5, 10, 30)
TRANSIENT = (*TRANSIENT_ERRORS, httpx.TransportError, httpx.HTTPStatusError)


def kafka_config(bootstrap: str, **extra) -> dict:
    # IPv4 first: the local broker advertises "localhost", which may resolve to ::1 where nothing listens.
    return {"bootstrap.servers": bootstrap, "broker.address.family": "v4", **extra}


def make_consumer(bootstrap: str, group: str, **extra) -> Consumer:
    return Consumer(kafka_config(bootstrap, **{
        "group.id": group, "enable.auto.commit": False, "auto.offset.reset": "earliest",
        "session.timeout.ms": 10000, "heartbeat.interval.ms": 1000, "max.poll.interval.ms": 300000, **extra}))


def make_producer(bootstrap: str, **extra) -> Producer:
    return Producer(kafka_config(bootstrap, **{"enable.idempotence": True, "acks": "all", "linger.ms": 5, **extra}))


class DeadLetterFailed(Exception):
    """The DLQ did not confirm the write; the offset stays uncommitted and the record is read again."""


@dataclass
class Paused:
    partition: TopicPartition
    until: float
    failures: int


@dataclass
class OrderEventConsumer:
    consumer: Consumer
    producer: Producer
    projector: Projector
    topic: str = TOPIC
    dlq_topic: str = DLQ_TOPIC
    monotonic: Callable[[], float] = time.monotonic
    paused: dict[tuple[str, int], Paused] = field(default_factory=dict)

    def subscribe(self) -> None:
        self.consumer.subscribe([self.topic])

    def poll_once(self, timeout_s: float = 1.0) -> str | None:
        """Handle at most one record. Returns what happened, or None if nothing arrived."""
        self._resume_due()
        message = self.consumer.poll(timeout_s)
        if message is None:
            return None
        if message.error():
            if message.error().code() != KafkaError._PARTITION_EOF:
                logger.warning("order_events_poll_error error=%s", message.error())
            return None
        try:
            snapshot = parse_snapshot(message.value())
        except MalformedEvent as error:
            return self._poison(message, str(error))
        try:
            applied = self.projector.apply(snapshot)
        except TRANSIENT as error:
            return self._paused(message, error)
        except DATA_ERRORS as error:
            # Valid by the schema but not storable (a value the columns refuse): poison as well.
            return self._poison(message, f"{type(error).__name__}: {error}")
        self._commit(message)
        self.paused.pop((message.topic(), message.partition()), None)
        metrics.ORDER_EVENTS.labels(applied.outcome).inc()
        logger.info("order_event order=%s seq=%d outcome=%s events=%s jobs=%d", applied.order_id, applied.seq,
                    applied.outcome, ",".join(applied.events) or "-", applied.jobs)
        return applied.outcome

    def _poison(self, message: Message, error: str) -> str:
        try:
            self._dead_letter(message, error)
        except DeadLetterFailed as failed:
            return self._paused(message, failed)  # read again, never committed past
        self._commit(message)
        metrics.ORDER_EVENTS.labels("dead_lettered").inc()
        return "dead_lettered"

    def _paused(self, message: Message, error: BaseException) -> str:
        self._pause(message, error)
        metrics.ORDER_EVENTS.labels("paused").inc()
        return "paused"

    def _commit(self, message: Message) -> None:
        self.consumer.commit(message=message, asynchronous=False)

    def _dead_letter(self, message: Message, error: str) -> None:
        outcome: dict = {}

        def delivered(err, _msg):
            outcome["error"] = err

        headers = [("error", error[:500].encode()), ("source_topic", message.topic().encode()),
                   ("source_partition", str(message.partition()).encode()),
                   ("source_offset", str(message.offset()).encode())]
        self.producer.produce(self.dlq_topic, key=message.key(), value=message.value(), headers=headers,
                              on_delivery=delivered)
        self.producer.flush(10)
        if outcome.get("error") is not None or "error" not in outcome:
            raise DeadLetterFailed(str(outcome.get("error", "no delivery report")))
        logger.warning("order_event_dead_lettered partition=%d offset=%d error=%s", message.partition(),
                       message.offset(), error[:200])

    def _pause(self, message: Message, error: BaseException) -> None:
        key = (message.topic(), message.partition())
        failures = self.paused[key].failures + 1 if key in self.paused else 1
        partition = TopicPartition(message.topic(), message.partition(), message.offset())
        self.consumer.pause([partition])
        self.consumer.seek(partition)  # read this record again when resumed
        delay = BACKOFF_S[min(failures, len(BACKOFF_S)) - 1]
        self.paused[key] = Paused(partition, self.monotonic() + delay, failures)
        logger.warning("order_events_paused partition=%d offset=%d failures=%d retry_in_s=%d error=%s",
                       message.partition(), message.offset(), failures, delay, type(error).__name__)

    def _resume_due(self) -> None:
        now = self.monotonic()
        for key, paused in list(self.paused.items()):
            if paused.until <= now and paused.until > 0:
                self.consumer.resume([TopicPartition(paused.partition.topic, paused.partition.partition)])
                paused.until = 0  # resumed; forgotten after the next success

    def close(self) -> None:
        self.consumer.close()
        self.producer.flush(5)


def run(stop: threading.Event, settings, heartbeat: Path = HEARTBEAT) -> None:
    from resolvelane.store import load_case_store

    cases = load_case_store(settings)
    from resolvelane.simulator.order_service import HttpOrderService

    fetch = HttpOrderService(settings.order_sim_url).snapshot if settings.order_sim_url else None
    consumer = OrderEventConsumer(make_consumer(settings.kafka_bootstrap_servers, settings.order_events_group),
                                  make_producer(settings.kafka_bootstrap_servers),
                                  Projector(cases, settings.projection_version, fetch))
    consumer.subscribe()
    logger.info("consumer_started topic=%s group=%s projection_version=%d gap_fetch=%s", TOPIC,
                settings.order_events_group, settings.projection_version, bool(fetch))
    try:
        heartbeat.touch()
        while not stop.is_set():
            try:
                consumer.poll_once(1.0)
            except KafkaException as error:
                logger.warning("consumer_error error=%s", error)
                stop.wait(1)
            heartbeat.touch()
    finally:
        consumer.close()
        cases.close()
        logger.info("consumer_stopped")


def main() -> int:
    from resolvelane.logs import configure_logging
    from resolvelane.settings import Settings

    settings = Settings.from_env(service="consumer")
    configure_logging(settings)
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())
    run(stop, settings)
    return 0


if __name__ == "__main__":
    sys.exit(main())

