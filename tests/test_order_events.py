"""The order-events consumer against a real broker: projection, gap fetch, DLQ, pauses, rebuilds
(Appendix A10.1; Appendix D, P1)."""

import json
import threading
import time
import uuid
from datetime import timedelta

import psycopg
import pytest
from confluent_kafka import TopicPartition

from resolvelane.events import order_events
from resolvelane.events.consumer import OrderEventConsumer, make_consumer, make_producer
from resolvelane.events.order_events import Projector, crossings, parse_snapshot
from resolvelane.orchestrator import inputs
from resolvelane.store import CaseStore
from resolvelane.store.orders import OrderStatusStore
from resolvelane.worker.jobs import JobRunner

from workflow_support import Clock, new_case, open_workflow, orchestrator, project, snapshot

CUSTOMER = "demo-customer-102"
ORDER = "demo-order-2204"


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(scratch_database, clock):
    return CaseStore(scratch_database, clock=clock)


class FakeMonotonic:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def produce(bootstrap, topic, *records):
    producer = make_producer(bootstrap)
    for record in records:
        value = record if isinstance(record, bytes) else json.dumps(record).encode()
        producer.produce(topic, key=ORDER.encode(), value=value)
    assert producer.flush(15) == 0


def consumer_for(store, bootstrap, topics, *, fetch=None, version=1, group=None, monotonic=None):
    topic, dlq = topics
    kafka = make_consumer(bootstrap, group or f"test-{uuid.uuid4().hex[:8]}")
    kafka.assign([TopicPartition(topic, 0)])
    return OrderEventConsumer(kafka, make_producer(bootstrap), Projector(store, version, fetch), topic, dlq,
                              **({"monotonic": monotonic} if monotonic else {}))


def drain(consumer, count, timeout_s=30, tick=None):
    outcomes, deadline = [], time.monotonic() + timeout_s
    while len(outcomes) < count and time.monotonic() < deadline:
        if tick:
            tick()
        outcome = consumer.poll_once(0.5)
        if outcome is not None:
            outcomes.append(outcome)
    return outcomes


def read_all(bootstrap, topic, wait_s=4):
    reader = make_consumer(bootstrap, f"reader-{uuid.uuid4().hex[:8]}")
    reader.assign([TopicPartition(topic, 0, 0)])
    records, deadline = [], time.monotonic() + wait_s
    while time.monotonic() < deadline:
        message = reader.poll(0.5)
        if message is not None and not message.error():
            records.append(message)
    reader.close()
    return records


def committed(consumer, topic):
    return consumer.consumer.committed([TopicPartition(topic, 0)], timeout=10)[0].offset


def wismo_at(orch, store, stage_snapshot):
    """A where-is-my-order workflow on the order, waiting in status_shared."""
    project(store, stage_snapshot)
    workflow = open_workflow(orch, new_case(store), "where_is_my_order")
    inputs.select_order(orch, CUSTOMER, workflow.key, ORDER, action_id=str(uuid.uuid4()))
    assert orch.workflows.workflow(workflow.key).state == "status_shared"
    return workflow.key


# --- pure parts --------------------------------------------------------------------------------

def test_transitions_come_from_stage_changes():
    assert crossings("accepted", "delivered") == ["picked_up", "delivered"]
    assert crossings(None, "picked_up") == ["picked_up"]
    assert crossings("delivered", "delivered") == []
    assert crossings("delivered", "placed") == []  # an older snapshot never moves a workflow back
    assert crossings("accepted", "cancelled", "platform") == ["cancelled_by_platform"]
    assert crossings("placed", "cancelled", "customer") == []  # the cancel command reports that itself


def test_a_malformed_event_is_poison():
    for raw in (b"not json", b"{}", json.dumps({**snapshot(), "stage": "delivred"}).encode(),
                json.dumps({**snapshot(), "seq": "9"}).encode(), json.dumps({**snapshot(), "extra": 1}).encode()):
        with pytest.raises(order_events.MalformedEvent):
            parse_snapshot(raw)
    assert parse_snapshot(json.dumps(snapshot()).encode()).seq == 1


# --- against Kafka -------------------------------------------------------------------------------

def test_gap_fetches_snapshot(store, kafka_bootstrap, kafka_topics):
    """Stored seq 3; seq 5 arrives (4 was lost) for an order with an open workflow: the order is
    fetched from the order service before any transition, and the fetched snapshot drives them."""
    orch = orchestrator(store)
    key = wismo_at(orch, store, snapshot(seq=3, stage="picked_up"))
    fetched = []

    def fetch(order_id):
        fetched.append(order_id)
        return snapshot(seq=6, stage="delivered")

    produce(kafka_bootstrap, kafka_topics[0], snapshot(seq=5, stage="picked_up"))
    consumer = consumer_for(store, kafka_bootstrap, kafka_topics, fetch=fetch)
    assert drain(consumer, 1) == ["gap_fetched"]
    assert fetched == [ORDER]
    row = OrderStatusStore(store).get(ORDER)
    assert (row.seq, row.stage) == (6, "delivered")
    assert committed(consumer, kafka_topics[0]) == 1
    JobRunner(orch).run_until_idle()
    assert orch.workflows.workflow(key).state == "delivered_check"
    consumer.close()


def test_a_gap_without_an_open_workflow_is_only_marked(store, kafka_bootstrap, kafka_topics):
    project(store, snapshot(seq=3, stage="picked_up"))
    produce(kafka_bootstrap, kafka_topics[0], snapshot(seq=5, stage="delivered"))
    consumer = consumer_for(store, kafka_bootstrap, kafka_topics,
                            fetch=lambda order_id: pytest.fail("no fetch without an open workflow"))
    assert drain(consumer, 1) == ["projected"]
    row = OrderStatusStore(store).get(ORDER)
    assert (row.seq, row.gap_after_seq) == (5, 3) and row.gap_at is not None
    consumer.close()


def test_dlq_then_newer_snapshot_emits_delivered(store, kafka_bootstrap, kafka_topics):
    """seq 8 (delivered) is malformed and goes to the DLQ; seq 9 shows delivered, so the workflow
    still gets `delivered`. The DLQ holds only the malformed event."""
    orch = orchestrator(store)
    key = wismo_at(orch, store, snapshot(seq=7, stage="picked_up"))
    poison = json.dumps({**snapshot(seq=8, stage="delivered"), "stage": "deliverd"}).encode()
    produce(kafka_bootstrap, kafka_topics[0], poison, snapshot(seq=9, stage="delivered"))
    consumer = consumer_for(store, kafka_bootstrap, kafka_topics, fetch=lambda order_id: snapshot(seq=9,
                                                                                                  stage="delivered"))
    assert drain(consumer, 2) == ["dead_lettered", "gap_fetched"]
    dead = read_all(kafka_bootstrap, kafka_topics[1])
    assert [message.value() for message in dead] == [poison]
    headers = dict(dead[0].headers())
    assert headers["source_offset"] == b"0" and b"stage" in headers["error"]
    assert committed(consumer, kafka_topics[0]) == 2
    JobRunner(orch).run_until_idle()
    assert orch.workflows.workflow(key).state == "delivered_check"
    consumer.close()


def test_db_outage_pauses_not_dlq(store, kafka_bootstrap, kafka_topics, monkeypatch):
    """A database fault pauses the partition and rewinds it; the event is applied once the
    database is back, the DLQ stays empty, and the offset is committed only then."""
    produce(kafka_bootstrap, kafka_topics[0], snapshot(seq=1, stage="placed"), snapshot(seq=2, stage="accepted"))
    real_project, failures = OrderStatusStore.project, []

    def flaky(self, **kwargs):
        if len(failures) < 2:
            failures.append(kwargs["seq"])
            raise psycopg.OperationalError("server closed the connection unexpectedly")
        return real_project(self, **kwargs)

    monkeypatch.setattr(OrderStatusStore, "project", flaky)
    monotonic = FakeMonotonic()
    consumer = consumer_for(store, kafka_bootstrap, kafka_topics, monotonic=monotonic)

    def tick():
        monotonic.now += 1.5  # time passes between polls, so the backoff ends

    outcomes = drain(consumer, 4, tick=tick)
    assert outcomes == ["paused", "paused", "projected", "projected"]
    assert failures == [1, 1]  # the same record, read again after each pause
    assert OrderStatusStore(store).get(ORDER).seq == 2
    assert read_all(kafka_bootstrap, kafka_topics[1], wait_s=2) == []
    assert committed(consumer, kafka_topics[0]) == 2
    consumer.close()


def test_projection_version_overwrites_old_rows(store, kafka_bootstrap, kafka_topics):
    """A consumer on projection_version 2 overwrites version-1 rows even with a lower seq; a
    version-1 consumer can then no longer overwrite them."""
    project(store, snapshot(seq=9, stage="delivered"), projection_version=1)
    produce(kafka_bootstrap, kafka_topics[0], snapshot(seq=3, stage="picked_up"))
    rebuilt = consumer_for(store, kafka_bootstrap, kafka_topics, version=2)
    assert drain(rebuilt, 1) == ["projected"]
    row = OrderStatusStore(store).get(ORDER)
    assert (row.projection_version, row.seq, row.stage) == (2, 3, "picked_up")
    assert project(store, snapshot(seq=10, stage="delivered"), projection_version=1).outcome == "stale"
    assert OrderStatusStore(store).versions() == {2: 1}
    rebuilt.close()


def test_old_replay_cannot_refresh_freshness(store, clock, kafka_bootstrap, kafka_topics):
    """Replaying seq 5 over seq 9 changes nothing: source_ts is the producer's, so the automatic
    guard still sees the projection's true age."""
    orch = orchestrator(store)
    late = snapshot(seq=9, stage="delivered", source_ts=clock() - timedelta(minutes=20),
                    eta=clock() - timedelta(minutes=80))
    project(store, late)
    workflow = open_workflow(orch, new_case(store), "late")
    inputs.select_order(orch, CUSTOMER, workflow.key, ORDER, action_id="pick")
    assert orch.workflows.workflow(workflow.key).state == "credit_offered"
    before = OrderStatusStore(store).get(ORDER)

    replay = snapshot(seq=5, stage="picked_up", source_ts=clock() - timedelta(minutes=1))
    produce(kafka_bootstrap, kafka_topics[0], replay)
    consumer = consumer_for(store, kafka_bootstrap, kafka_topics)
    assert drain(consumer, 1) == ["stale"]
    after = OrderStatusStore(store).get(ORDER)
    assert (after.seq, after.source_ts, after.updated_at) == (9, before.source_ts, before.updated_at)

    inputs.submit_form(orch, CUSTOMER, workflow.key, uuid.uuid4(), [])
    moved = orch.workflows.workflow(workflow.key)
    assert moved.state == "awaiting_approval"  # 20 minutes old: not fresh enough to decide automatically
    consumer.close()


def test_rebuild_concurrent_with_live_no_lost_update(scratch_database, reopen, clock):
    """[race] A rebuild replaying old snapshots and the live consumer writing the newest one, at
    once, in two processes, 200 times: the newest snapshot always wins, and no update is lost."""
    live_store = CaseStore(scratch_database, clock=clock)
    rebuild_store = CaseStore(reopen(scratch_database), clock=clock)
    live, rebuild = Projector(live_store, 2), Projector(rebuild_store, 2)
    project(live_store, snapshot(seq=1, stage="placed"), projection_version=1)
    for iteration in range(200):
        old_seq, new_seq = 2 * iteration + 2, 2 * iteration + 3
        barrier, errors = threading.Barrier(2), []

        def run(projector, data):
            try:
                barrier.wait(5)
                projector.apply(parse_snapshot(data))
            except Exception as error:
                errors.append(error)

        threads = [threading.Thread(target=run, args=(rebuild, snapshot(seq=old_seq, stage="accepted"))),
                   threading.Thread(target=run, args=(live, snapshot(seq=new_seq, stage="picked_up")))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        assert errors == [], iteration
        row = OrderStatusStore(live_store).get(ORDER)
        assert (row.projection_version, row.seq, row.stage) == (2, new_seq, "picked_up"), iteration


def test_rebuild_group_replays_the_topic_while_live_continues(store, kafka_bootstrap, kafka_topics):
    """A rebuild consumer group reads the retained topic from the start into version 2 while the
    live consumer, already on version 2, writes newer events: every order ends at its newest seq."""
    orders = [f"demo-order-{n}" for n in range(3000, 3005)]
    history = [{**snapshot(order_id=order, seq=seq, stage=stage)} for order in orders
               for seq, stage in ((1, "placed"), (2, "accepted"), (3, "picked_up"))]
    producer = make_producer(kafka_bootstrap)
    for record in history:
        producer.produce(kafka_topics[0], key=record["order_id"].encode(), value=json.dumps(record).encode())
    producer.flush(15)
    for record in history:  # version 1 already holds them
        project(store, record, projection_version=1)

    rebuild = consumer_for(store, kafka_bootstrap, kafka_topics, version=2, group="rebuild")
    live = consumer_for(store, kafka_bootstrap, kafka_topics, version=2, group="live")
    # The live group is at the end of the topic; new events arrive as the rebuild runs.
    live.consumer.assign([TopicPartition(kafka_topics[0], 0, len(history))])
    for order in orders:
        producer.produce(kafka_topics[0], key=order.encode(),
                         value=json.dumps(snapshot(order_id=order, seq=4, stage="delivered")).encode())
    producer.flush(15)
    done = {"rebuild": 0, "live": 0}
    deadline = time.monotonic() + 40
    while (done["rebuild"] < len(history) + len(orders) or done["live"] < len(orders)) and time.monotonic() < deadline:
        for name, consumer in (("rebuild", rebuild), ("live", live)):
            if consumer.poll_once(0.2) is not None:
                done[name] += 1
    assert done == {"rebuild": len(history) + len(orders), "live": len(orders)}
    rows = [OrderStatusStore(store).get(order) for order in orders]
    assert {(row.projection_version, row.seq, row.stage) for row in rows} == {(2, 4, "delivered")}
    assert OrderStatusStore(store).versions() == {2: len(orders)}
    rebuild.close()
    live.close()


# --- review findings 1 and 10: nothing stops a partition for good, nothing is lost ----------------

def test_a_nul_character_or_an_out_of_range_number_is_poison():
    """Postgres cannot store U+0000 in text, a seq beyond bigint, or a shortage beyond integer:
    the schema refuses them, so they go to the DLQ instead of failing at the database."""
    shortage = {"item_id": "burger", "short_qty": 2**31}
    for data in ({**snapshot(), "customer_id": "demo-customer-102\u0000"},
                 {**snapshot(), "items": [{"item_id": "burger", "name": "Bur\u0000ger", "quantity": 1,
                                           "unit_price_minor": 650}]},
                 {**snapshot(), "seq": 2**63}, {**snapshot(), "packing_exceptions": [shortage]},
                 {**snapshot(), "total_minor": 2**63}):
        with pytest.raises(order_events.MalformedEvent):
            parse_snapshot(json.dumps(data).encode())


def test_a_database_data_error_dead_letters_the_event_and_the_partition_goes_on(store, kafka_bootstrap,
                                                                                 kafka_topics, monkeypatch):
    produce(kafka_bootstrap, kafka_topics[0], snapshot(seq=1, stage="placed"), snapshot(seq=2, stage="accepted"))
    real_project = OrderStatusStore.project

    def refuses_seq_1(self, **kwargs):
        if kwargs["seq"] == 1:
            raise psycopg.errors.UntranslatableCharacter("unsupported Unicode escape sequence")
        return real_project(self, **kwargs)

    monkeypatch.setattr(OrderStatusStore, "project", refuses_seq_1)
    consumer = consumer_for(store, kafka_bootstrap, kafka_topics)
    assert drain(consumer, 2) == ["dead_lettered", "projected"]
    assert len(read_all(kafka_bootstrap, kafka_topics[1])) == 1
    assert committed(consumer, kafka_topics[0]) == 2
    consumer.close()


@pytest.mark.parametrize("failure", ["malformed", "unreachable"])
def test_a_failed_gap_fetch_projects_the_event_with_the_gap_marked(store, kafka_bootstrap, kafka_topics, failure):
    """The healthy event is never dead-lettered for a bad fetch: it is projected, with the gap marked."""
    import httpx

    orch = orchestrator(store)
    wismo_at(orch, store, snapshot(seq=3, stage="picked_up"))

    def fetch(order_id):
        if failure == "unreachable":
            raise httpx.ConnectError("order service down")
        return {"schema": "order-snapshot/1", "order_id": order_id}

    produce(kafka_bootstrap, kafka_topics[0], snapshot(seq=5, stage="delivered"))
    consumer = consumer_for(store, kafka_bootstrap, kafka_topics, fetch=fetch)
    assert drain(consumer, 1) == ["projected"]
    row = OrderStatusStore(store).get(ORDER)
    assert (row.seq, row.stage, row.gap_after_seq) == (5, "delivered", 3)
    assert read_all(kafka_bootstrap, kafka_topics[1], wait_s=2) == []
    assert committed(consumer, kafka_topics[0]) == 1
    consumer.close()


def test_a_failed_dlq_write_reads_the_bad_event_again(store, kafka_bootstrap, kafka_topics, monkeypatch):
    from resolvelane.events.consumer import DeadLetterFailed

    poison = b"not json"
    produce(kafka_bootstrap, kafka_topics[0], poison, snapshot(seq=1, stage="placed"))
    monotonic = FakeMonotonic()
    consumer = consumer_for(store, kafka_bootstrap, kafka_topics, monotonic=monotonic)
    real, attempts = consumer._dead_letter, []

    def unconfirmed_once(message, error):
        attempts.append(message.offset())
        if len(attempts) == 1:
            raise DeadLetterFailed("no delivery report")
        return real(message, error)

    monkeypatch.setattr(consumer, "_dead_letter", unconfirmed_once)

    def tick():
        monotonic.now += 1.5

    assert drain(consumer, 3, tick=tick) == ["paused", "dead_lettered", "projected"]
    assert attempts == [0, 0]
    assert [message.value() for message in read_all(kafka_bootstrap, kafka_topics[1])] == [poison]
    assert committed(consumer, kafka_topics[0]) == 2
    consumer.close()


def test_the_offset_is_committed_only_after_the_projection_commits(store, kafka_bootstrap, kafka_topics,
                                                                    monkeypatch):
    """Review finding 16: committing the offset first would lose the event on a crash between the
    two. At the moment of each offset commit, the event's projection row is already stored."""
    produce(kafka_bootstrap, kafka_topics[0], snapshot(seq=1, stage="placed"), snapshot(seq=2, stage="accepted"))
    consumer = consumer_for(store, kafka_bootstrap, kafka_topics)
    seen = []
    real_commit = consumer._commit

    def commit(message):
        row = OrderStatusStore(store).get(ORDER)
        seen.append((message.offset(), row.seq if row else None))
        real_commit(message)

    monkeypatch.setattr(consumer, "_commit", commit)
    assert drain(consumer, 2) == ["projected", "projected"]
    assert seen == [(0, 1), (1, 2)]
    consumer.close()


# --- recheck E: a parse failure of any kind is a malformed event ----------------------------------

DEEP = b"[" * 200_000 + b"]" * 200_000          # json.loads raises RecursionError, not ValueError


def test_deeply_nested_json_is_malformed():
    with pytest.raises(order_events.MalformedEvent):
        parse_snapshot(DEEP)


def test_deeply_nested_json_is_dead_lettered_and_the_partition_goes_on(store, kafka_bootstrap, kafka_topics):
    produce(kafka_bootstrap, kafka_topics[0], DEEP, snapshot(seq=1, stage="placed"))
    consumer = consumer_for(store, kafka_bootstrap, kafka_topics)
    assert drain(consumer, 2) == ["dead_lettered", "projected"]
    assert committed(consumer, kafka_topics[0]) == 2
    consumer.close()
