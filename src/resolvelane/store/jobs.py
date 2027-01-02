"""The internal jobs queue (DESIGN §3.7): a Postgres table claimed with ``FOR UPDATE SKIP LOCKED``.

A job is enqueued in the transaction of its cause (inside the caller's unit of work, when there
is one), so it exists if and only if the cause committed. ``dedup_key`` makes a cause enqueue
its job once, however often it is retried. A claim takes a lease with a fresh token; only that
token can finish or fail the job, so a worker that lost its lease cannot overwrite a newer
attempt. A job that fails ``MAX_ATTEMPTS`` times is ``dead``, with its error, and never blocks
other jobs, unless its caller says it must not give up (a workflow waits on it): then it stays
``ready`` and is retried, backing off up to an hour, for as long as it fails (``stuck``).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta

from psycopg.types.json import Jsonb

from resolvelane.domain.workflow import Job
from resolvelane.store.cases import CaseStore, _utc

MAX_ATTEMPTS = 5
BACKOFF_S = (2, 8, 30, 120)
MAX_BACKOFF_S = 3600      # a stuck job's delay doubles from 120 s up to an hour


def backoff_s(attempts: int) -> int:
    """The delay after the ``attempts``-th failure."""
    if attempts <= len(BACKOFF_S):
        return BACKOFF_S[attempts - 1]
    return min(MAX_BACKOFF_S, BACKOFF_S[-1] * 2 ** (attempts - len(BACKOFF_S)))


class JobStore:
    def __init__(self, cases: CaseStore):
        self.cases = cases

    def enqueue(self, kind: str, payload: dict, *, ready_at: datetime | None = None,
                dedup_key: str | None = None) -> bool:
        """False if a job with this dedup key exists already."""
        now = self.cases.clock()
        with self.cases._connection(writes=True) as db:
            row = db.execute(
                "INSERT INTO jobs (job_id, kind, payload, ready_at, dedup_key, created_at) "
                "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (dedup_key) DO NOTHING RETURNING 1 AS new",
                (uuid.uuid4(), kind, Jsonb(payload), ready_at or now, dedup_key, now)).fetchone()
        return row is not None

    def claim(self, now: datetime, *, kinds: tuple[str, ...] | None = None, limit: int = 10,
              lease_s: float = 30.0) -> list[Job]:
        """Take up to ``limit`` due jobs, including running ones whose lease expired."""
        token = uuid.uuid4()
        kind_filter = "AND kind = ANY(%(kinds)s)" if kinds else ""
        with self.cases.database.connection() as connection, connection.transaction():
            rows = connection.execute(
                f"""UPDATE jobs SET state = 'running', attempts = attempts + 1, lease_token = %(token)s,
                        lease_until = %(until)s
                    WHERE job_id IN (
                        SELECT job_id FROM jobs
                        WHERE ((state = 'ready' AND ready_at <= %(now)s)
                               OR (state = 'running' AND lease_until <= %(now)s)) {kind_filter}
                        ORDER BY ready_at LIMIT %(limit)s FOR UPDATE SKIP LOCKED)
                    RETURNING job_id, kind, payload, attempts, lease_token, ready_at""",
                {"token": token, "until": now + timedelta(seconds=lease_s), "now": now, "limit": limit,
                 "kinds": list(kinds) if kinds else None}).fetchall()
        return [Job(row["job_id"], row["kind"], row["payload"], row["attempts"], row["lease_token"],
                    _utc(row["ready_at"])) for row in rows]

    def finish(self, job: Job) -> bool:
        """Mark done, inside the job's own unit of work when it has one, so the effect and the
        completion commit together. False if the lease was lost."""
        with self.cases._connection(writes=True) as db:
            row = db.execute("UPDATE jobs SET state = 'done', finished_at = %s, lease_token = NULL "
                             "WHERE job_id = %s AND lease_token = %s RETURNING 1 AS ok",
                             (self.cases.clock(), job.job_id, job.lease_token)).fetchone()
        return row is not None

    def fail(self, job: Job, error: str, now: datetime, *, give_up: bool = True, permanent: bool = False,
             hand_over: dict | None = None) -> str:
        """Back off, or give up after MAX_ATTEMPTS. Returns ``ready``, ``dead``, or ``stuck`` (past
        MAX_ATTEMPTS but kept ``ready`` because ``give_up`` is false). A ``permanent`` failure,
        one that retrying cannot fix, is ``dead`` at once. ``hand_over`` (a payload) queues a
        ``hand_over`` job in the same transaction as the failure, once per job (its dedup key is
        the flag), so a busy case or a worker that dies cannot lose it."""
        spent = job.attempts >= MAX_ATTEMPTS
        dead = (spent and give_up) or permanent
        delay = backoff_s(job.attempts)
        with self.cases.database.connection() as connection, connection.transaction():
            row = connection.execute(
                "UPDATE jobs SET state = %s, ready_at = %s, last_error = %s, lease_token = NULL, lease_until = NULL, "
                "finished_at = %s WHERE job_id = %s AND lease_token = %s RETURNING 1 AS ok",
                ("dead" if dead else "ready", now + timedelta(seconds=delay), error[:500], now if dead else None,
                 job.job_id, job.lease_token)).fetchone()
            if row is not None and hand_over is not None:
                connection.execute(
                    "INSERT INTO jobs (job_id, kind, payload, ready_at, dedup_key, created_at) "
                    "VALUES (%s, 'hand_over', %s, %s, %s, %s) ON CONFLICT (dedup_key) DO NOTHING",
                    (uuid.uuid4(), Jsonb(hand_over), now, f"hand_over:{job.job_id}", now))
        return "dead" if dead else "stuck" if spent else "ready"

    def retry_later(self, job: Job, at: datetime) -> None:
        """Put a job back without counting an attempt (it found nothing to do yet)."""
        with self.cases.database.connection() as connection, connection.transaction():
            connection.execute("UPDATE jobs SET state = 'ready', ready_at = %s, attempts = attempts - 1, "
                               "lease_token = NULL, lease_until = NULL WHERE job_id = %s AND lease_token = %s",
                               (at, job.job_id, job.lease_token))

    def jobs(self, kind: str | None = None, state: str | None = None) -> list[dict]:
        """For tests and the operator: jobs by kind and state, oldest first."""
        with self.cases._connection() as db:
            return db.execute("SELECT * FROM jobs WHERE (%s::text IS NULL OR kind = %s) "
                              "AND (%s::text IS NULL OR state = %s) ORDER BY created_at, job_id",
                              (kind, kind, state, state)).fetchall()

    def depth(self) -> dict[str, int]:
        with self.cases._connection() as db:
            return {row["state"]: row["n"] for row in db.execute(
                "SELECT state, count(*) AS n FROM jobs GROUP BY state").fetchall()}
