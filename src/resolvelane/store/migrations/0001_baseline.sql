-- ResolveLane v2 baseline: the whole schema the code reads, self-contained (Appendix C7.1).
-- A fresh install runs this file on an empty database and needs nothing earlier; v1's SQLite
-- migrations are folded in. Later phases add numbered files (0002_*.sql, ...) that only expand.
--
-- The runner (resolvelane.store.migrate) applies each file in one transaction, under an advisory
-- lock and a lock timeout, and records it in schema_migrations.

CREATE TABLE cases (
    case_id           text PRIMARY KEY,
    customer_id       text NOT NULL,
    created_at        timestamptz NOT NULL,
    order_id          text,
    status            text NOT NULL CHECK (status IN ('open', 'needs_review', 'resolved')),
    issues            jsonb NOT NULL,
    pending_issues    jsonb NOT NULL,
    review_notes      jsonb NOT NULL,
    status_changed_at timestamptz NOT NULL
);
CREATE INDEX cases_by_customer ON cases (customer_id, created_at);
CREATE INDEX cases_by_status ON cases (status, status_changed_at, case_id);

CREATE TABLE case_messages (
    case_id   text NOT NULL REFERENCES cases (case_id),
    seq       integer NOT NULL,
    role      text NOT NULL,
    text      text NOT NULL,
    sent_at   timestamptz NOT NULL,
    citations jsonb NOT NULL,
    author_id text,
    trace     jsonb,  -- the reply trace; replies stored before traces existed have none
    PRIMARY KEY (case_id, seq)
);

CREATE TABLE case_transitions (
    case_id     text NOT NULL REFERENCES cases (case_id),
    seq         integer NOT NULL,
    at          timestamptz NOT NULL,
    from_status text NOT NULL,
    to_status   text NOT NULL,
    actor_role  text NOT NULL,
    actor_id    text,
    note        text NOT NULL,
    PRIMARY KEY (case_id, seq)
);

CREATE TABLE case_summaries (
    case_id    text NOT NULL REFERENCES cases (case_id),
    version    integer NOT NULL,
    covers     integer NOT NULL,
    text       text NOT NULL,
    created_at timestamptz NOT NULL,
    PRIMARY KEY (case_id, version)
);

-- Idempotency receipts, scoped to the caller (a customer or a support agent).
CREATE TABLE receipts (
    customer_id     text NOT NULL,
    idempotency_key text NOT NULL,
    fingerprint     text NOT NULL,
    response        text NOT NULL,
    created_at      timestamptz NOT NULL,
    PRIMARY KEY (customer_id, idempotency_key)
);
CREATE INDEX receipts_by_age ON receipts (created_at);

CREATE TABLE refunds (
    refund_id       text PRIMARY KEY,
    case_id         text NOT NULL REFERENCES cases (case_id),
    order_id        text NOT NULL,
    currency        text NOT NULL,
    created_at      timestamptz NOT NULL,
    status          text NOT NULL CHECK (status IN ('proposed', 'approved', 'rejected')),
    decided_version integer,
    decided_at      timestamptz,
    decided_by      text,
    decision_note   text NOT NULL
);
CREATE INDEX refunds_by_case ON refunds (case_id, created_at);
CREATE INDEX refunds_by_order ON refunds (order_id, status);

CREATE TABLE refund_versions (
    refund_id          text NOT NULL REFERENCES refunds (refund_id),
    version            integer NOT NULL,
    lines              jsonb NOT NULL,
    delivery_fee_minor integer NOT NULL,
    amount_minor       integer NOT NULL,
    reason             text NOT NULL,
    author_role        text NOT NULL,
    author_id          text,
    created_at         timestamptz NOT NULL,
    PRIMARY KEY (refund_id, version)
);

-- The outbox: one payment per approved refund, written with the approval, sent afterwards.
CREATE TABLE payments (
    payment_id         text PRIMARY KEY,
    refund_id          text NOT NULL UNIQUE REFERENCES refunds (refund_id),
    case_id            text NOT NULL REFERENCES cases (case_id),
    amount_minor       integer NOT NULL,
    currency           text NOT NULL,
    created_at         timestamptz NOT NULL,
    status             text NOT NULL CHECK (status IN ('pending', 'succeeded', 'failed', 'unconfirmed')),
    attempts           integer NOT NULL,
    next_attempt_at    timestamptz NOT NULL,
    provider_refund_id text,
    last_error         text NOT NULL,
    completed_at       timestamptz
);
CREATE INDEX payments_due ON payments (status, next_attempt_at);

-- The record of what was proposed, decided and paid is never rewritten, whoever writes to the
-- database. The errors use SQLSTATE 23000, so drivers report them as integrity errors.
CREATE FUNCTION refuse_change() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION '%', TG_ARGV[0] USING ERRCODE = 'integrity_constraint_violation';
END
$$;

CREATE TRIGGER refund_versions_are_immutable BEFORE UPDATE ON refund_versions
    FOR EACH ROW EXECUTE FUNCTION refuse_change('refund versions are immutable');
CREATE TRIGGER refund_versions_are_kept BEFORE DELETE ON refund_versions
    FOR EACH ROW EXECUTE FUNCTION refuse_change('refund versions are immutable');
CREATE TRIGGER refund_decisions_are_final BEFORE UPDATE ON refunds
    FOR EACH ROW WHEN (OLD.status <> 'proposed') EXECUTE FUNCTION refuse_change('a decided refund cannot change');
CREATE TRIGGER refunds_are_kept BEFORE DELETE ON refunds
    FOR EACH ROW EXECUTE FUNCTION refuse_change('refunds are kept');
CREATE TRIGGER payment_amounts_are_fixed BEFORE UPDATE OF refund_id, amount_minor, currency ON payments
    FOR EACH ROW EXECUTE FUNCTION refuse_change('a payment amount cannot change');
CREATE TRIGGER payment_outcomes_are_final BEFORE UPDATE ON payments
    FOR EACH ROW WHEN (OLD.status IN ('succeeded', 'failed'))
    EXECUTE FUNCTION refuse_change('a completed payment cannot change');
CREATE TRIGGER payments_are_kept BEFORE DELETE ON payments
    FOR EACH ROW EXECUTE FUNCTION refuse_change('payments are kept');
