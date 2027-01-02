"""Workflow rows, their events and transitions, claim forms, input signals and packing exceptions.

Every method that writes a case's rows runs inside the caller's ``cases.write(case_key(...))``
unit of work and refuses to run outside it (``_require_case``): the orchestrator's transitions
commit with the cause that produced them, under the case lock, and the workflow rows are locked
after the case, sorted by reason and instance (Appendix A9.1).
"""

from __future__ import annotations

import uuid
from datetime import datetime

from psycopg.types.json import Jsonb

from resolvelane.domain.workflow import (ClaimForm, InputSignal, OrderStatusRow, PackingException, Workflow,
                                         WorkflowKey)
from resolvelane.store.cases import CaseStore, _utc


def _workflow(row: dict) -> Workflow:
    return Workflow(case_id=row["case_id"], reason=row["reason"], instance=row["instance"], state=row["state"],
                    version=row["version"], release=row["release"], terminal=row["terminal"],
                    order_id=row["order_id"], context=dict(row["context"]), created_at=_utc(row["created_at"]),
                    updated_at=_utc(row["updated_at"]), follows_instance=row["follows_instance"],
                    timer_at=_utc(row["timer_at"]), timer_event=row["timer_event"],
                    timer_action=row["timer_action"], timer_version=row["timer_version"],
                    sla_breached_at=_utc(row["sla_breached_at"]))


def _form(row: dict) -> ClaimForm:
    items = row["items"]
    return ClaimForm(form_id=row["form_id"], case_id=row["case_id"], reason=row["reason"], instance=row["instance"],
                     order_id=row["order_id"], kind=row["kind"],
                     items=tuple((item["item_id"], item["qty"]) for item in items.get("items", [])),
                     submitted_at=_utc(row["submitted_at"]), eligible_until=_utc(row["eligible_until"]),
                     auto_eligible=row["auto_eligible"], delivered_at=_utc(row["delivered_at"]),
                     photo_key=row["photo_key"], details=dict(items.get("details", {})))


def order_status_row(row: dict) -> OrderStatusRow:
    return OrderStatusRow(row["order_id"], row["projection_version"], row["seq"], row["stage"], row["customer_id"],
                          row["snapshot"], _utc(row["source_ts"]), _utc(row["updated_at"]), _utc(row["gap_at"]),
                          row["gap_after_seq"])


class WorkflowStore:
    def __init__(self, cases: CaseStore):
        self.cases = cases

    @property
    def clock(self):
        return self.cases.clock

    # --- reads ------------------------------------------------------------------------

    def workflows(self, case_id: str, *, lock: bool = False, live_only: bool = False) -> list[Workflow]:
        """The case's workflows sorted by (reason, instance); ``lock`` takes their row locks, in that
        order, inside the caller's unit of work (after the case lock)."""
        if lock:
            self.cases.require_case_lock(case_id)
        query = "SELECT * FROM case_workflows WHERE case_id = %s" + (" AND NOT terminal" if live_only else "")
        query += " ORDER BY reason, instance" + (" FOR UPDATE" if lock else "")
        with self.cases._connection() as db:
            return [_workflow(row) for row in db.execute(query, (case_id,)).fetchall()]

    def workflow(self, key: WorkflowKey, *, lock: bool = False) -> Workflow | None:
        if lock:
            self.cases.require_case_lock(key.case_id)
        with self.cases._connection() as db:
            row = db.execute("SELECT * FROM case_workflows WHERE case_id = %s AND reason = %s AND instance = %s"
                             + (" FOR UPDATE" if lock else ""), (key.case_id, key.reason, key.instance)).fetchone()
        return _workflow(row) if row else None

    def latest_instance(self, case_id: str, reason: str) -> Workflow | None:
        with self.cases._connection() as db:
            row = db.execute("SELECT * FROM case_workflows WHERE case_id = %s AND reason = %s "
                             "ORDER BY instance DESC LIMIT 1", (case_id, reason)).fetchone()
        return _workflow(row) if row else None

    def transitions(self, key: WorkflowKey) -> list[dict]:
        with self.cases._connection() as db:
            return db.execute("SELECT * FROM workflow_transitions WHERE case_id = %s AND reason = %s AND instance = %s "
                              "ORDER BY version", (key.case_id, key.reason, key.instance)).fetchall()

    def applied_events(self, key: WorkflowKey) -> list[dict]:
        with self.cases._connection() as db:
            return db.execute("SELECT * FROM workflow_events WHERE case_id = %s AND reason = %s AND instance = %s "
                              "ORDER BY received_at, event_id", (key.case_id, key.reason, key.instance)).fetchall()

    def event_kind(self, key: WorkflowKey, event_id: uuid.UUID) -> str | None:
        """The kind of an event already applied to the workflow under this ID, if any."""
        with self.cases._connection() as db:
            row = db.execute("SELECT kind FROM workflow_events WHERE case_id = %s AND reason = %s AND instance = %s "
                             "AND event_id = %s", (key.case_id, key.reason, key.instance, event_id)).fetchone()
        return row["kind"] if row else None

    def ignored_events(self, key: WorkflowKey) -> list[dict]:
        with self.cases._connection() as db:
            return db.execute("SELECT * FROM workflow_ignored_events WHERE case_id = %s AND reason = %s "
                              "AND instance = %s ORDER BY at", (key.case_id, key.reason, key.instance)).fetchall()

    def due_timers(self, now: datetime, limit: int = 100) -> list[tuple[WorkflowKey, int]]:
        """Due timers, found without locks (Appendix A9.1): the job that acts rechecks under the locks.
        A timer whose job is queued already (``timer:<key>:<version>``, see sweep_timers) is left
        out, so timers with slow or failing jobs never hide the ones behind them."""
        with self.cases._connection() as db:
            rows = db.execute(
                "SELECT case_id, reason, instance, timer_version FROM case_workflows w WHERE timer_at <= %s "
                "AND NOT EXISTS (SELECT 1 FROM jobs WHERE dedup_key = 'timer:' || w.case_id || '/' || w.reason "
                "|| '/' || w.instance || ':' || w.timer_version) ORDER BY timer_at LIMIT %s", (now, limit)).fetchall()
        return [(WorkflowKey(row["case_id"], row["reason"], row["instance"]), row["timer_version"]) for row in rows]

    def open_workflows_for_order(self, order_id: str) -> list[WorkflowKey]:
        with self.cases._connection() as db:
            rows = db.execute("SELECT case_id, reason, instance FROM case_workflows WHERE order_id = %s AND NOT terminal "
                              "ORDER BY case_id, reason, instance", (order_id,)).fetchall()
        return [WorkflowKey(row["case_id"], row["reason"], row["instance"]) for row in rows]

    def v1_refunds_for_order(self, order_id: str) -> int:
        """v1 refunds of the order, in any case, that are proposed or approved."""
        with self.cases._connection() as db:
            row = db.execute("SELECT count(*) AS n FROM refunds WHERE order_id = %s AND status IN ('proposed', 'approved')",
                             (order_id,)).fetchone()
        return row["n"]

    def remedies_for_order(self, order_id: str) -> list[dict]:
        """Workflow remedies of the order, in any case, that are pending or issued: automatic or
        approved by a person, for any reason (one compensation per claim, recheck decision 1)."""
        with self.cases._connection() as db:
            rows = db.execute(
                "SELECT case_id, reason, instance, context -> 'remedy' AS remedy FROM case_workflows "
                "WHERE order_id = %s AND context -> 'remedy' ->> 'state' IN ('effect_pending', 'issued') "
                "ORDER BY case_id, reason, instance", (order_id,)).fetchall()
        return [{"key": WorkflowKey(row["case_id"], row["reason"], row["instance"]), **row["remedy"]} for row in rows]

    def voids_for_order(self, order_id: str) -> list[WorkflowKey]:
        """Workflows of any case that asked for the void of the order's hold."""
        with self.cases._connection() as db:
            rows = db.execute("SELECT case_id, reason, instance FROM case_workflows WHERE order_id = %s "
                              "AND context -> 'remedy' ->> 'rung' = 'void'", (order_id,)).fetchall()
        return [WorkflowKey(row["case_id"], row["reason"], row["instance"]) for row in rows]

    def case_owner(self, case_id: str) -> tuple[str, int] | None:
        with self.cases._connection() as db:
            row = db.execute("SELECT owner, claim_generation FROM cases WHERE case_id = %s", (case_id,)).fetchone()
        return (row["owner"], row["claim_generation"]) if row else None

    def case_customer(self, case_id: str) -> str | None:
        with self.cases._connection() as db:
            row = db.execute("SELECT customer_id FROM cases WHERE case_id = %s", (case_id,)).fetchone()
        return row["customer_id"] if row else None

    # --- workflow writes ------------------------------------------------------------------

    def insert_workflow(self, workflow: Workflow) -> None:
        self.cases.require_case_lock(workflow.case_id)
        with self.cases._connection(writes=True) as db:
            db.execute(
                """INSERT INTO case_workflows (case_id, reason, instance, state, version, release, terminal, order_id,
                       context, follows_instance, timer_at, timer_event, timer_action, timer_version, created_at,
                       updated_at)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (workflow.case_id, workflow.reason, workflow.instance, workflow.state, workflow.version,
                 workflow.release, workflow.terminal, workflow.order_id, Jsonb(workflow.context),
                 workflow.follows_instance, workflow.timer_at, workflow.timer_event, workflow.timer_action,
                 workflow.timer_version, workflow.created_at, workflow.updated_at))

    def update_workflow(self, workflow: Workflow) -> None:
        self.cases.require_case_lock(workflow.case_id)
        with self.cases._connection(writes=True) as db:
            db.execute(
                """UPDATE case_workflows SET state = %s, version = %s, terminal = %s, order_id = %s, context = %s,
                       timer_at = %s, timer_event = %s, timer_action = %s, timer_version = %s, sla_breached_at = %s,
                       updated_at = %s
                   WHERE case_id = %s AND reason = %s AND instance = %s""",
                (workflow.state, workflow.version, workflow.terminal, workflow.order_id, Jsonb(workflow.context),
                 workflow.timer_at, workflow.timer_event, workflow.timer_action, workflow.timer_version,
                 workflow.sla_breached_at, workflow.updated_at, workflow.case_id, workflow.reason,
                 workflow.instance))

    def claim_event(self, key: WorkflowKey, event_id: uuid.UUID, kind: str, source: str, at: datetime) -> bool:
        """Claim one application of an event to one workflow, before any effect (Appendix A9.2).
        False: it was applied already."""
        self.cases.require_case_lock(key.case_id)
        with self.cases._connection(writes=True) as db:
            row = db.execute(
                "INSERT INTO workflow_events (case_id, reason, instance, event_id, kind, source, received_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING RETURNING 1 AS claimed",
                (key.case_id, key.reason, key.instance, event_id, kind, source, at)).fetchone()
        return row is not None

    def append_transition(self, key: WorkflowKey, version: int, from_state: str, to_state: str,
                          event_id: uuid.UUID, event: str, actor: str, at: datetime) -> None:
        self.cases.require_case_lock(key.case_id)
        with self.cases._connection(writes=True) as db:
            db.execute(
                "INSERT INTO workflow_transitions (case_id, reason, instance, version, from_state, to_state, event_id, "
                "event, actor, at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (key.case_id, key.reason, key.instance, version, from_state, to_state, event_id, event, actor, at))

    def ignore_event(self, key: WorkflowKey, event_id: uuid.UUID, kind: str, state: str, at: datetime) -> None:
        self.cases.require_case_lock(key.case_id)
        with self.cases._connection(writes=True) as db:
            db.execute(
                "INSERT INTO workflow_ignored_events (case_id, reason, instance, event_id, kind, state, at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                (key.case_id, key.reason, key.instance, event_id, kind, state, at))

    def set_owner(self, case_id: str, owner: str, bump_claim: bool = False) -> None:
        """Change who may speak on the case (Appendix A5). P3's claims call this with bump_claim."""
        self.cases.require_case_lock(case_id)
        with self.cases._connection(writes=True) as db:
            db.execute("UPDATE cases SET owner = %s, claim_generation = claim_generation + %s WHERE case_id = %s",
                       (owner, 1 if bump_claim else 0, case_id))

    # --- claim forms --------------------------------------------------------------------------

    def insert_form(self, form: ClaimForm) -> bool:
        """False if a form with this ID was already submitted (a retried submission)."""
        self.cases.require_case_lock(form.case_id)
        items = {"items": [{"item_id": item_id, "qty": qty} for item_id, qty in form.items], "details": form.details}
        with self.cases._connection(writes=True) as db:
            row = db.execute(
                """INSERT INTO claim_forms (form_id, case_id, reason, instance, order_id, kind, items, photo_key,
                       delivered_at, submitted_at, eligible_until, auto_eligible)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING RETURNING 1 AS new""",
                (form.form_id, form.case_id, form.reason, form.instance, form.order_id, form.kind, Jsonb(items),
                 form.photo_key, form.delivered_at, form.submitted_at, form.eligible_until,
                 form.auto_eligible)).fetchone()
        return row is not None

    def form(self, form_id: uuid.UUID | str) -> ClaimForm | None:
        with self.cases._connection() as db:
            row = db.execute("SELECT * FROM claim_forms WHERE form_id = %s", (str(form_id),)).fetchone()
        return _form(row) if row else None

    # --- packing exceptions ------------------------------------------------------------------

    def packing_exceptions(self, order_id: str, *, lock: bool = False) -> list[PackingException]:
        with self.cases._connection() as db:
            rows = db.execute("SELECT * FROM packing_exceptions WHERE order_id = %s ORDER BY item_id"
                              + (" FOR UPDATE" if lock else ""), (order_id,)).fetchall()
        return [PackingException(row["packing_exception_id"], row["version"], row["order_id"], row["item_id"],
                                 row["short_qty"], row["consumed_qty"]) for row in rows]

    def consume_packing_exception(self, case_id: str, order_id: str, item_id: str, qty: int) -> bool:
        """Take ``qty`` of the item's open shortage for an automatic decision; False if it is not there."""
        self.cases.require_case_lock(case_id)
        with self.cases._connection(writes=True) as db:
            row = db.execute("UPDATE packing_exceptions SET consumed_qty = consumed_qty + %s "
                             "WHERE order_id = %s AND item_id = %s AND consumed_qty + %s <= short_qty RETURNING 1 AS ok",
                             (qty, order_id, item_id, qty)).fetchone()
        return row is not None

    def release_packing_exception(self, case_id: str, order_id: str, item_id: str, qty: int) -> None:
        """Give back what an automatic decision consumed, when its effect was refused."""
        self.cases.require_case_lock(case_id)
        with self.cases._connection(writes=True) as db:
            db.execute("UPDATE packing_exceptions SET consumed_qty = greatest(consumed_qty - %s, 0) "
                       "WHERE order_id = %s AND item_id = %s", (qty, order_id, item_id))

    def record_packing_exception(self, order_id: str, item_id: str, short_qty: int) -> None:
        """From the packing system's record in an order snapshot. A changed shortage is a new version;
        what an automatic decision already consumed stays consumed."""
        with self.cases._connection(writes=True) as db:
            db.execute(
                """INSERT INTO packing_exceptions (packing_exception_id, order_id, item_id, short_qty)
                   VALUES (%s, %s, %s, %s)
                   ON CONFLICT (order_id, item_id) DO UPDATE SET short_qty = excluded.short_qty,
                       version = packing_exceptions.version + 1
                   WHERE packing_exceptions.short_qty <> excluded.short_qty
                     AND excluded.short_qty >= packing_exceptions.consumed_qty""",
                (uuid.uuid4(), order_id, item_id, short_qty))

    # --- input signals (Appendix A12.0) ------------------------------------------------------

    def next_input_seq(self, case_id: str) -> int:
        self.cases.require_case_lock(case_id)
        with self.cases._connection(writes=True) as db:
            row = db.execute("UPDATE cases SET last_input_seq = last_input_seq + 1 WHERE case_id = %s "
                             "RETURNING last_input_seq", (case_id,)).fetchone()
        if row is None:
            raise LookupError(f"no case {case_id}")
        return row["last_input_seq"]

    def insert_signal(self, signal: InputSignal) -> None:
        self.cases.require_case_lock(signal.case_id)
        with self.cases._connection(writes=True) as db:
            db.execute("INSERT INTO input_signals (case_id, input_seq, safety_kw, human_kw, reason, top_reasons) "
                       "VALUES (%s, %s, %s, %s, %s, %s)",
                       (signal.case_id, signal.input_seq, signal.safety_kw, signal.human_kw, signal.reason,
                        Jsonb(list(signal.top_reasons)) if signal.top_reasons else None))

    def record_screening(self, case_id: str, input_seq: int, reason: str, top_reasons: tuple[str, ...],
                         safety_score: float, at: datetime) -> bool:
        """The screening job's result. False if the input was screened already."""
        self.cases.require_case_lock(case_id)
        with self.cases._connection(writes=True) as db:
            row = db.execute("UPDATE input_signals SET reason = %s, top_reasons = %s, safety_score = %s, screened_at = %s "
                             "WHERE case_id = %s AND input_seq = %s AND screened_at IS NULL RETURNING 1 AS done",
                             (reason, Jsonb(list(top_reasons)), safety_score, at, case_id, input_seq)).fetchone()
        return row is not None

    def signals(self, case_id: str) -> list[InputSignal]:
        with self.cases._connection() as db:
            rows = db.execute("SELECT * FROM input_signals WHERE case_id = %s ORDER BY input_seq", (case_id,)).fetchall()
        return [InputSignal(row["case_id"], row["input_seq"], row["safety_kw"], row["human_kw"], row["reason"],
                            tuple(row["top_reasons"] or ()), row["safety_score"], _utc(row["screened_at"]))
                for row in rows]

    # --- the order-status projection, read side ------------------------------------------------

    def orders_for_customer(self, customer_id: str) -> list[OrderStatusRow]:
        with self.cases._connection() as db:
            rows = db.execute("SELECT * FROM order_status WHERE customer_id = %s ORDER BY source_ts DESC",
                              (customer_id,)).fetchall()
        return [order_status_row(row) for row in rows]

    def order_status(self, order_id: str) -> OrderStatusRow | None:
        with self.cases._connection() as db:
            row = db.execute("SELECT * FROM order_status WHERE order_id = %s", (order_id,)).fetchone()
        return order_status_row(row) if row else None

