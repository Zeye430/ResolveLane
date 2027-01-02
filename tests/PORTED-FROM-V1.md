# The v1 suite on Postgres: what changed, and why

Phase P0 ports v1's 480 tests (at `59c2a41`) to Postgres only. All 480 still run: 479 keep
their names and one is renamed. Every test that changed is listed below, with the reason. A
test not listed changed only its import, from `resolvelane.case_store` to `resolvelane.store`.

Check this list against the collected test IDs:

    git worktree add /tmp/v1 59c2a41 && (cd /tmp/v1 && PYTHONPATH=src python -m pytest --collect-only -q | grep :: | sort) > v1.txt
    python -m pytest --collect-only -q | grep :: | sort > v2.txt
    comm -23 v1.txt v2.txt      # only test_reopening_does_not_migrate_again (renamed, below)

## How every test runs now

- **Postgres only.** `tests/conftest.py` points every store at `RESOLVELANE_TEST_DATABASE_URL`
  (by default the `resolvelane_test` database of the compose `postgres` on localhost). A store
  built without a database (`CaseStore()`, v1's in-memory SQLite) gets an empty **scratch
  schema** of its own, with the baseline applied. An autouse fixture drops it after the test.
- **A restart** in v1 reopened a SQLite file (`CaseStore(path)` twice). Now the test opens a
  new connection pool on the same schema (the `reopen` fixture), which is the same as a new
  process.
- **Direct database writes**, used to check that triggers refuse edits, go through
  `psycopg` on the scratch schema. `sqlite3.IntegrityError` becomes `psycopg.IntegrityError`,
  because the trigger functions raise SQLSTATE 23000.

## Intentional changes, test by test

| Test | v1 | Now | Why |
|---|---|---|---|
| `test_case_store.py::test_case_survives_reopening_the_database` | SQLite file reopened | the scratch schema reopened with a new pool | Postgres only |
| `test_case_store.py::test_failed_commit_stores_neither_the_case_nor_the_receipt` | `sqlite3.IntegrityError` | `psycopg.IntegrityError` | driver |
| `test_case_store.py::test_reopening_does_not_migrate_again` → **`test_migrating_again_applies_nothing`** | reopening a file kept `user_version` 6 | a second `migrate()` applies nothing, and the schema version is 1 (the baseline) | migrations no longer run when a store opens, and v1's six SQLite steps are folded into one baseline |
| `test_case_store.py::test_database_from_a_newer_version_is_refused` | `PRAGMA user_version = 99` | a `schema_migrations` row with version 99; `SchemaMismatch` | same check, Postgres bookkeeping |
| `test_case_store.py::test_database_location_comes_from_settings` | `RESOLVELANE_DATABASE` file path | `RESOLVELANE_DATABASE_URL` through `Settings` | Postgres URL; `settings.py` |
| `test_case_store.py::test_retry_after_a_restart_is_replayed_over_http` | two apps on one SQLite file | two apps on one schema, the second with a new pool | restart = new process |
| `test_payments.py::approved_case`, `test_retried_approval_creates_no_second_payment` (the fixture behind 15 payment tests) | `demo-agent-301` proposes **and** approves | `demo-agent-301` proposes, `demo-agent-302` approves | **no self-approval** (Appendix D, P0): the fixture now has two actors |
| `test_payments.py::test_payments_survive_a_restart` | SQLite reopen; `sqlite3` UPDATE/DELETE refused | reopened pool; the same statements refused through `psycopg` | Postgres only |
| `test_metrics.py::test_review_queue_and_outbox_are_read_from_the_records` | agent 301 approves their own proposal | agent 302 approves | no self-approval |
| `test_refunds.py::test_refunds_survive_a_restart_and_cannot_be_rewritten` | agent 301 revises and approves; SQLite reopen | agent 302 approves the revision 301 wrote; reopened pool; `psycopg` | no self-approval; Postgres only |
| `test_refunds.py::test_saying_a_refund_is_approved_needs_an_approved_refund` | `Desk(tmp_path sqlite)` | `Desk(scratch_database)` | Postgres only |
| `test_recognition.py::test_model_call_does_not_hold_the_case_lock` | another thread acquires the store's `RLock` during recognition | during recognition the store has no session idle in a transaction (`pg_stat_activity`), and another thread locks and commits a case | v1's process lock is gone; locks are transaction-scoped advisory locks in Postgres |
| `test_reply_agent.py::test_agent_call_does_not_hold_the_case_lock` | the same, with the `RLock` | the same check on the second turn of an existing case: no open transaction, and another thread locks **that case** and commits | the same property, now across processes |
| `test_support_desk.py::test_transitions_survive_a_restart`, `test_traces_survive_a_restart` | SQLite reopen | reopened pool | Postgres only |
| `test_support_desk.py::test_usage_without_prices_is_counted_in_tokens_only_and_old_traces_have_none` | rewrote the trace JSON with `sqlite3` | rewrites the `jsonb` trace with `psycopg` | the trace column is `jsonb` |
| `test_reply_agent.py::test_agent_review_request_moves_the_case_to_review` | one review note, the agent's | the `human_request` workflow's hand-off note, then the agent's | P1 review finding 3: a workflow hand-off reaches the staff queue with its reason |

The two lock-test ports were checked against a broken store: with phase 2 of a chat turn
wrapped in `cases.write()`, both fail (`[1, True] != [0, True]`).

## Self-approval: two actors, and the negative tests

No v1 test needed an agent to approve their own proposal, except as a fixture shortcut. Those
fixtures now use a second agent (above). New tests:

- `test_refunds.py::test_an_agent_cannot_approve_their_own_proposal`: 403, the refund stays
  proposed with no payment, and a second agent can approve it.
- `test_refunds.py::test_an_agent_cannot_approve_their_own_revision`: the author of the
  version decides, not the author of the refund.
- `test_migrations.py::test_fresh_install` (smoke): the proposer's approval gets 403 on the
  freshly installed app, and the second agent's approval goes through.

## New in P0 (39 tests)

`test_store.py` (the unit of work across two pools, snapshots, the import and settings
boundaries, two workers sending a payment once), `test_migrations.py` (`test_fresh_install`,
`test_migration_lock_timeout`, a second migrator timing out, numbering), `test_logs.py` (the
JSON line, trace IDs over HTTP and per payment attempt, spans, settings),
`test_simulators.py` (llm-sim, payment-sim, order-sim, the worker), two in
`test_case_store.py` (a database without a schema is refused; only `postgresql://` URLs), and
the two self-approval tests.

## Changed in P1

P1 adds migration `0002` (the reason workflows). No v1 test changed its behaviour:

- `test_case_store.py::test_migrating_again_applies_nothing` now expects the schema version to
  be the highest migration file's number (2), not 1.
- `test_migrations.py` reads the current version from the migration files
  (`supported_version()`) instead of assuming the baseline is the newest, so the P0 expand and
  rollback tests keep testing "one ahead" as migrations are added.
- `test_store.py`: the list of case tables includes the P1 tables, and the static check that
  every case write holds `write(case_key)` accepts `require_case_lock(case_id)` as well.
- The chat turn's idempotency fingerprint includes the new optional `reason` only when it is
  set, so receipts stored before P1 still replay.
