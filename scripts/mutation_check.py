"""Remove each money and ordering guard in turn and check that a test fails (review finding 16).

    .venv/bin/python scripts/mutation_check.py [name ...]

Each mutation edits one line of the source, runs the tests that should catch it, and puts the
line back. A mutation that leaves the tests green is a guard nobody would miss: the script
prints it and exits non-zero. Needs the test database (and Kafka for the offset mutation).
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "resolvelane"
FAST = ["tests/test_money_guards.py", "tests/test_orchestrator.py", "tests/test_cancellation.py",
        "tests/test_workflow_turn.py", "tests/test_reason_paths.py", "tests/test_one_compensation.py",
        "tests/test_order_tracking.py", "tests/test_stuck_jobs.py"]

# (name, file, the guard as written, the guard removed, tests)
MUTATIONS = [
    ("packing exception required", "orchestrator/rules.py",
     "if not form.items or any(shortages.get(item_id, 0) < qty for item_id, qty in form.items):",
     "if not form.items:", FAST),
    ("48-hour window", "orchestrator/rules.py",
     "if form is None or order is None or not form.auto_eligible or form.submitted_at > form.eligible_until:",
     "if form is None or order is None:", FAST),
    ("every remedy on the order blocks an automatic one", "orchestrator/rules.py",
     '    return not any(remedy["key"] != step.workflow.key',
     '    return True or any(remedy["key"] != step.workflow.key', FAST + ["tests/test_one_compensation.py"]),
    ("the order lock for automatic decisions", "orchestrator/rules.py",
     "        step.orchestrator.cases.lock(order_key(step.workflow.order_id))\n"
     "    if step.orchestrator.workflows.v1_refunds_for_order",
     "        pass\n    if step.orchestrator.workflows.v1_refunds_for_order", ["tests/test_money_guards.py"]),
    ("low and medium bands only", "orchestrator/rules.py",
     'if band not in ("low", "medium") or limit is None or', "if limit is None or", FAST),
    ("the band limit", "orchestrator/rules.py",
     "or amount_minor <= 0 or amount_minor > limit:", "or amount_minor <= 0:", FAST),
    ("timer version", "orchestrator/engine.py",
     "if (workflow is None or workflow.timer_version != timer_version or workflow.timer_at is None",
     "if (workflow is None or workflow.timer_at is None", FAST),
    ("timer due time", "orchestrator/engine.py",
     "                or workflow.timer_at > now):", "                or False):", FAST),
    ("claim generation", "services/workflow_turn.py",
     'return owner[0] != "staff" and (claim_generation is None or owner[1] == claim_generation)',
     'return owner[0] != "staff"', FAST),
    ("offset committed after the database", "events/consumer.py",
     "        try:\n            applied = self.projector.apply(snapshot)",
     "        self._commit(message)\n        try:\n            applied = self.projector.apply(snapshot)",
     ["tests/test_order_events.py"]),
    ("10-minute cancel wait", "orchestrator/rules.py",
     "return requested is not None and step.now - requested >= CANCEL_WAIT",
     "return requested is not None", FAST),
    ("items belong to the order", "orchestrator/inputs.py",
     "if item_id not in ordered or qty <= 0:", "if qty <= 0 and item_id in ordered:", FAST),
    ("form quantity cap", "orchestrator/inputs.py",
     "if seen[item_id] > ordered[item_id]:", "if False:", FAST),
    ("job lease token", "store/jobs.py",
     "\"WHERE job_id = %s AND lease_token = %s RETURNING 1 AS ok\"",
     "\"WHERE job_id = %s AND %s IS NOT NULL RETURNING 1 AS ok\"", FAST),
    ("no remedy of nothing", "orchestrator/rules.py",
     "    if request.amount_minor <= 0:\n        raise RemedyInvalid", "    if False:\n        raise RemedyInvalid",
     FAST),
    ("v1's refund blocks an automatic credit", "orchestrator/rules.py",
     "    if step.orchestrator.workflows.v1_refunds_for_order(step.workflow.order_id):", "    if False:", FAST),
    ("one void per order", "orchestrator/rules.py",
     "    return any(key != step.workflow.key for key in step.orchestrator.workflows.voids_for_order("
     "step.workflow.order_id))", "    return False", FAST),
    ("a reused form ID is refused", "orchestrator/inputs.py",
     "            if same != (key.case_id, key.reason, key.instance, workflow.order_id, form.items):",
     "            if False:", FAST),
    ("the order lock in already_released", "orchestrator/rules.py",
     "        step.orchestrator.cases.lock(order_key(step.workflow.order_id))\n    return any(key != step.workflow.key",
     "        pass\n    return any(key != step.workflow.key", ["tests/test_money_guards.py"]),
    ("an approved v1 refund counts", "store/workflows.py",
     "status IN ('proposed', 'approved')", "status IN ('proposed')", FAST),
    ("nothing to release is already cancelled", "orchestrator/rules.py",
     '    if payment.get("state") in ("refunded", "voided"):\n        return True',
     '    if False:\n        return True', FAST),
    ("an unknown amount is not 0", "orchestrator/rules.py",
     '    return payment.get("amount_minor") is not None and int(payment["amount_minor"]) <= 0',
     '    return int(payment.get("amount_minor") or 0) <= 0', FAST),
    ("v1 proposal refuses a second compensation", "services/support_desk.py",
     "        _refuse_second_compensation(cases, case.order_id)\n", "", FAST),
    ("v1 approval refuses a second compensation", "services/support_desk.py",
     "        _refuse_second_compensation(cases, refund.order_id)\n", "", FAST),
    ("v1 draft dropped after a workflow remedy", "services/support_chat.py",
     "    existing = support_desk.workflow_remedy(cases, order.order_id)\n    if existing is not None:",
     "    existing = None\n    if existing is not None:", FAST),
    ("a platform cancel seen by the progress check opens the cancellation", "orchestrator/reasons/where_is_my_order.yaml",
     "guard: cancelled_by_others, to: closed, effect: open_cancellation}", "guard: cancelled_by_others, to: closed}",
     FAST),
    ("item claims need an item", "orchestrator/inputs.py",
     "        if key.reason in ITEM_CLAIMS and not items:", "        if False:", FAST),
    ("a 4xx is permanent", "worker/jobs.py",
     "    return isinstance(error, httpx.HTTPStatusError) and 400 <= error.response.status_code < 500",
     "    return False and isinstance(error, httpx.HTTPStatusError) and 400 <= error.response.status_code < 500",
     FAST),
    ("a stuck job reaches a person", "worker/jobs.py",
     "                    elif job.attempts >= MAX_ATTEMPTS and not _gives_up(job):",
     "                    elif False:", FAST),
    ("a lost fifth attempt skips no hand-over", "worker/jobs.py",
     "                    elif job.attempts >= MAX_ATTEMPTS and not _gives_up(job):",
     "                    elif job.attempts == MAX_ATTEMPTS and not _gives_up(job):", FAST),
    ("a hand-over is retried, never dead", "worker/jobs.py",
     '    if job.kind == "hand_over":\n        return False', '    if False:\n        return False', FAST),
    ("a hand-over reopens a resolved case", "services/workflow_turn.py",
     "HAND_OVER_REOPENS_RESOLVED = True", "HAND_OVER_REOPENS_RESOLVED = bool(0)", FAST),
    ("rule 0 needs an uncaptured hold", "orchestrator/rules.py",
     '    return bool(result) and result.get("payment", {}).get("state") == "authorized"',
     "    return bool(result)", FAST),
]


def run(name, relative, guard, removed, tests) -> bool:
    path = SRC / relative
    original = path.read_text(encoding="utf-8")
    if original.count(guard) != 1:
        print(f"ERROR {name}: the guard is not found exactly once in {relative}")
        return False
    path.write_text(original.replace(guard, removed), encoding="utf-8")
    try:
        result = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:warnings", *tests],
                                cwd=ROOT, capture_output=True, text=True, timeout=900)
    finally:
        path.write_text(original, encoding="utf-8")
    caught = result.returncode != 0
    failed = next((line for line in result.stdout.splitlines() if line.startswith("FAILED")), "")
    print(f"{'caught ' if caught else 'MISSED '} {name}: {failed[7:].split(' - ')[0] if caught else 'all green'}")
    return caught


def main(names) -> int:
    chosen = [m for m in MUTATIONS if not names or m[0] in names]
    missed = [m[0] for m in chosen if not run(*m)]
    print(f"{len(chosen) - len(missed)} of {len(chosen)} mutations caught")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
