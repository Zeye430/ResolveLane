-- Phase P1: contact reasons, the per-reason workflows the orchestrator runs, the signals every
-- customer input leaves, structured claim forms, packing exceptions, the jobs queue and the
-- order-status projection fed by the Kafka consumer (DESIGN §3.3, §3.7, §9; Appendix A9, A10,
-- A12.0, A15). Expand only: nothing earlier changes meaning, so a P0 image still runs on it.
--
-- One file, not several: a rolled-back image runs on its own version or one newer, so the whole
-- phase is one expand step.

-- A reference table, so adding a reason is an insert, not an enum migration.
CREATE TABLE contact_reasons (
    reason           text PRIMARY KEY,
    priority_default text NOT NULL CHECK (priority_default IN ('SAFETY', 'MONEY', 'GENERAL'))
);
INSERT INTO contact_reasons (reason, priority_default) VALUES
    ('where_is_my_order', 'GENERAL'), ('late', 'MONEY'), ('never_arrived', 'MONEY'),
    ('missing_items', 'MONEY'), ('wrong_items', 'MONEY'), ('quality_damage', 'MONEY'),
    ('cancellation', 'MONEY'), ('order_change', 'GENERAL'), ('courier_problem', 'GENERAL'),
    ('allergy_safety', 'SAFETY'), ('payment_question', 'MONEY'), ('account', 'GENERAL'),
    ('human_request', 'GENERAL');

-- Ownership is orthogonal to workflow state (Appendix A5): handing a case to a person changes
-- owner, never a workflow. last_input_seq numbers the customer's inputs (Appendix A6).
ALTER TABLE cases
    ADD COLUMN owner text NOT NULL DEFAULT 'ai' CHECK (owner IN ('ai', 'queue', 'staff')),
    ADD COLUMN claim_generation integer NOT NULL DEFAULT 0,
    ADD COLUMN last_input_seq integer NOT NULL DEFAULT 0;

-- One row per case, reason and instance. A later contact about a closed reason opens a new
-- instance (follows_instance links it). order_id and context hold what the machine learned
-- (the identified order, the form, the command it is waiting on); terminal mirrors the
-- machine's terminal states so the consumer can find open workflows of an order.
CREATE TABLE case_workflows (
    case_id          text NOT NULL REFERENCES cases,
    reason           text NOT NULL REFERENCES contact_reasons,
    instance         integer NOT NULL DEFAULT 1 CHECK (instance >= 1),
    state            text NOT NULL,
    version          integer NOT NULL DEFAULT 0,
    release          text NOT NULL,
    terminal         boolean NOT NULL DEFAULT false,
    order_id         text,
    context          jsonb NOT NULL DEFAULT '{}',
    follows_instance integer,
    timer_at         timestamptz,
    timer_event      text,
    timer_action     text,
    timer_version    integer NOT NULL DEFAULT 0,
    sla_breached_at  timestamptz,
    created_at       timestamptz NOT NULL,
    updated_at       timestamptz NOT NULL,
    PRIMARY KEY (case_id, reason, instance),
    CHECK (timer_at IS NULL OR (timer_event IS NULL) <> (timer_action IS NULL))
);
CREATE INDEX due_timers ON case_workflows (timer_at) WHERE timer_at IS NOT NULL;
CREATE INDEX open_workflows_by_order ON case_workflows (order_id) WHERE NOT terminal;
-- At most one live instance of a reason per case.
CREATE UNIQUE INDEX one_live_instance ON case_workflows (case_id, reason) WHERE NOT terminal;

-- Each application of an event to one workflow, claimed before any effect (Appendix A9.2).
CREATE TABLE workflow_events (
    case_id     text NOT NULL,
    reason      text NOT NULL,
    instance    integer NOT NULL,
    event_id    uuid NOT NULL,
    kind        text NOT NULL,
    source      text NOT NULL,
    received_at timestamptz NOT NULL,
    PRIMARY KEY (case_id, reason, instance, event_id),
    FOREIGN KEY (case_id, reason, instance) REFERENCES case_workflows
);

CREATE TABLE workflow_transitions (
    case_id    text NOT NULL,
    reason     text NOT NULL,
    instance   integer NOT NULL,
    version    integer NOT NULL,
    from_state text NOT NULL,
    to_state   text NOT NULL,
    event_id   uuid NOT NULL,
    event      text NOT NULL,
    actor      text NOT NULL,
    at         timestamptz NOT NULL,
    PRIMARY KEY (case_id, reason, instance, version),
    FOREIGN KEY (case_id, reason, instance) REFERENCES case_workflows
);

CREATE TABLE workflow_ignored_events (
    case_id  text NOT NULL,
    reason   text NOT NULL,
    instance integer NOT NULL,
    event_id uuid NOT NULL,
    kind     text NOT NULL,
    state    text NOT NULL,
    at       timestamptz NOT NULL,
    PRIMARY KEY (case_id, reason, instance, event_id),
    FOREIGN KEY (case_id, reason, instance) REFERENCES case_workflows
);

-- What every customer input raised, written in the transaction that stores the message, before
-- any owner or staleness check can drop the reply (Appendix A12.0).
CREATE TABLE input_signals (
    case_id      text NOT NULL REFERENCES cases,
    input_seq    integer NOT NULL,
    safety_kw    boolean NOT NULL,
    human_kw     boolean NOT NULL,
    reason       text,
    top_reasons  jsonb,
    safety_score real,
    screened_at  timestamptz,
    PRIMARY KEY (case_id, input_seq)
);

-- The customer's structured claim, with items picked from the order. auto_eligible only when
-- submitted within the window (48 h after delivery).
CREATE TABLE claim_forms (
    form_id        uuid PRIMARY KEY,
    case_id        text NOT NULL REFERENCES cases,
    reason         text NOT NULL,
    instance       integer NOT NULL,
    order_id       text NOT NULL,
    kind           text NOT NULL,
    items          jsonb NOT NULL,
    photo_key      text,
    delivered_at   timestamptz,
    submitted_at   timestamptz NOT NULL,
    eligible_until timestamptz NOT NULL,
    auto_eligible  boolean NOT NULL,
    CHECK (NOT auto_eligible OR submitted_at <= eligible_until),
    UNIQUE (form_id, case_id, order_id),
    FOREIGN KEY (case_id, reason, instance) REFERENCES case_workflows
);

-- Written by the merchant's packing system (through the order snapshot); consumed_qty is taken
-- by an automatic decision so the same shortage pays once.
CREATE TABLE packing_exceptions (
    packing_exception_id uuid PRIMARY KEY,
    version              integer NOT NULL DEFAULT 1,
    order_id             text NOT NULL,
    item_id              text NOT NULL,
    short_qty            integer NOT NULL CHECK (short_qty > 0),
    consumed_qty         integer NOT NULL DEFAULT 0,
    CHECK (consumed_qty BETWEEN 0 AND short_qty),
    UNIQUE (order_id, item_id)
);

-- Internal jobs (timers, screening, workflow events from the consumer, effects), created in the
-- transaction of their cause and claimed with SKIP LOCKED. dedup_key makes a cause enqueue once.
CREATE TABLE jobs (
    job_id      uuid PRIMARY KEY,
    kind        text NOT NULL,
    payload     jsonb NOT NULL,
    state       text NOT NULL DEFAULT 'ready' CHECK (state IN ('ready', 'running', 'done', 'dead')),
    ready_at    timestamptz NOT NULL,
    attempts    integer NOT NULL DEFAULT 0,
    lease_token uuid,
    lease_until timestamptz,
    last_error  text,
    dedup_key   text UNIQUE,
    created_at  timestamptz NOT NULL,
    finished_at timestamptz
);
CREATE INDEX jobs_ready ON jobs (ready_at) WHERE state IN ('ready', 'running');

-- The order-status projection (Appendix A10.1). Written only if (projection_version, seq) is
-- newer; freshness is the producer's source_ts, never our write time (updated_at is for lag).
CREATE TABLE order_status (
    order_id           text PRIMARY KEY,
    projection_version integer NOT NULL,
    seq                bigint NOT NULL,
    stage              text NOT NULL,
    customer_id        text NOT NULL,
    snapshot           jsonb NOT NULL,
    source_ts          timestamptz NOT NULL,
    updated_at         timestamptz NOT NULL,
    gap_at             timestamptz,
    gap_after_seq      bigint
);

-- The workflow record is append-only, like the money record.
CREATE TRIGGER workflow_transitions_are_kept BEFORE UPDATE OR DELETE ON workflow_transitions
    FOR EACH ROW EXECUTE FUNCTION refuse_change('workflow transitions are append-only');
CREATE TRIGGER workflow_events_are_kept BEFORE UPDATE OR DELETE ON workflow_events
    FOR EACH ROW EXECUTE FUNCTION refuse_change('workflow events are append-only');
