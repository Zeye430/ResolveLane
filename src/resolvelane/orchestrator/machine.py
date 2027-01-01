"""Reason modules as data: one state machine per contact reason, loaded from ``reasons/*.yaml``.

A module names its states, transitions (from, on, guard, to, effect), the tools the model may
use in each state, timers, events emitted on entering a state, and the reply templates. Guards
and effects are only *named* here; they are Python functions registered in
``resolvelane.orchestrator.rules``, so YAML picks behaviour but cannot define it (DESIGN §3.3).

Every event a machine reacts to is listed in ``EVENTS`` with the sources that may produce it.
No source is the model: a model can call a tool whose *result* produces an event
(``select_order`` → ``order_identified``), but nothing it writes is an event. ``check_machine``
checks a machine as data, the CI check of Appendix D (P1): every state is reachable, every
non-terminal state has an exit, nothing leaves a terminal state, money effects sit only on
guarded transitions or approvals, nothing goes from ``remedy_pending`` to a terminal state, and
every name a module uses is registered.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import timedelta
from functools import cache
from pathlib import Path

import yaml

REASONS_DIR = Path(__file__).resolve().parent / "reasons"

# Where events come from. "model" is deliberately absent.
SOURCES = frozenset({
    "tool_result",      # a tool's successful result, checked by code (select_order → order_identified)
    "form",             # the customer's structured form
    "customer_action",  # a structured button: cancel, confirm, done, ask for review
    "approval",         # a staff decision on a proposal (P3 builds the desk side)
    "staff",            # a staff action on the case, such as closing a queued report
    "order_event",      # a stage change in the order-status projection (the Kafka consumer)
    "timer",            # a workflow timer
    "internal",         # emitted by the orchestrator on entering a state, in the same transaction
    "command_result",   # the outcome of an effect, recorded by the worker that ran it
})

EVENTS: dict[str, frozenset[str]] = {name: frozenset(sources) for name, sources in {
    "opened": {"internal"},
    "evaluated": {"internal"},
    "order_identified": {"tool_result", "customer_action", "internal"},  # internal: from the opening workflow
    "charges_read": {"tool_result"},
    "form_submitted": {"form"},
    "cancel_pressed": {"customer_action"},
    "change_confirmed": {"customer_action"},
    "partial_refund_requested": {"customer_action"},
    "review_requested": {"customer_action"},
    "dispute_raised": {"customer_action"},
    "account_change_requested": {"customer_action"},
    "customer_done": {"customer_action"},
    "approved": {"approval"},
    "rejected": {"approval"},
    "staff_closed": {"staff"},
    "picked_up": {"order_event"},
    "delivered": {"order_event"},
    "cancelled_by_platform": {"order_event"},
    "form_timeout": {"timer"},
    "idle_timeout": {"timer"},
    "progress_check": {"timer"},
    "cancel_poll": {"timer"},
    "effect_confirmed": {"command_result"},
    "effect_refused": {"command_result"},
    "cancel_cancelled": {"command_result"},
    "cancel_not_cancelled": {"command_result"},
    "cancel_pending": {"command_result"},
    "change_applied": {"command_result"},
    "change_refused": {"command_result"},
    "note_added": {"command_result"},
}.items()}

# The tools a state may offer. Each reads, renders a form, or proposes; none causes an effect.
# A tool whose result produces an event names it here.
TOOLS: dict[str, str | None] = {
    "get_recent_orders": None,
    "select_order": "order_identified",
    "get_order_status": None,
    "get_order_items": None,
    "open_claim_form": None,      # renders a form token; the submission is the customer's
    "offer_cancel": None,         # renders the cancel button
    "offer_change": None,         # renders the change summary to confirm
    "search_help_center": None,
    "get_case_status": None,
    "get_charges": "charges_read",
    "get_credit_balance": None,
    "request_human": None,        # changes the case owner (Appendix A5), never a workflow state
}

MONEY_EFFECTS = frozenset({"issue_auto_remedy", "issue_remedy", "issue_void"})
_DURATION = re.compile(r"^(\d+)(s|m|h|d)$")
_UNITS = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days"}


class MachineError(ValueError):
    """A reason module that cannot be loaded."""


def duration(text: str) -> timedelta:
    match = _DURATION.match(str(text).strip())
    if match is None:
        raise MachineError(f"bad duration {text!r}; use for example 30s, 30m, 24h")
    return timedelta(**{_UNITS[match.group(2)]: int(match.group(1))})


@dataclass(frozen=True)
class Transition:
    source: str            # from-state
    event: str
    target: str
    guard: str | None = None
    effect: str | None = None


@dataclass(frozen=True)
class Timer:
    state: str
    after: timedelta
    event: str | None = None
    action: str | None = None  # a one-shot action instead of an event; no transition


@dataclass(frozen=True)
class Machine:
    reason: str
    priority: str
    initial: str
    terminal: frozenset[str]
    states: tuple[str, ...]
    transitions: tuple[Transition, ...]
    timers: dict[str, Timer]
    tools_by_state: dict[str, tuple[str, ...]]
    on_entry: dict[str, str]
    replies: dict[str, str]
    form_kind: str | None = None
    window_hours: int = 48
    extra: dict = field(default_factory=dict)

    def transitions_for(self, state: str, event: str) -> list[Transition]:
        """In declaration order: the first whose guard passes wins."""
        return [t for t in self.transitions if t.source == state and t.event == event]

    def tools(self, state: str) -> tuple[str, ...]:
        return self.tools_by_state.get(state, ())

    def is_terminal(self, state: str) -> bool:
        return state in self.terminal

    @property
    def events(self) -> frozenset[str]:
        return frozenset({t.event for t in self.transitions} | {t.event for t in self.timers.values() if t.event}
                         | set(self.on_entry.values()))


def parse_machine(data: dict) -> Machine:
    try:
        workflow = data["workflow"]
        terminal = frozenset(workflow["terminal"])
        declared = list(workflow.get("states") or [])
        raw_transitions = workflow["transitions"]
    except (KeyError, TypeError) as error:
        raise MachineError(f"reason module {data.get('reason')!r} lacks {error}") from None
    seen: list[str] = []

    def note(state: str) -> None:
        if state not in seen:
            seen.append(state)

    note(workflow["initial"])
    for state in declared:
        note(state)
    items = []
    for item in raw_transitions:
        if True in item:  # YAML 1.1 reads the key `on` as a boolean
            item = {**{key: value for key, value in item.items() if key is not True}, "on": item[True]}
        sources = item["from"] if isinstance(item["from"], list) else [item["from"]]
        items.append((sources, item))
        for state in sources:
            if state != "*":
                note(state)
        note(item["to"])
    non_terminal = [state for state in seen if state not in terminal]
    transitions = []
    for sources, item in items:
        expanded = non_terminal if sources == ["*"] else sources
        for state in expanded:
            transitions.append(Transition(state, item["on"], item["to"], item.get("guard"), item.get("effect")))
    timers = {}
    for state, spec in (workflow.get("timers") or {}).items():
        timers[state] = Timer(state, duration(spec["after"]), spec.get("event"), spec.get("action"))
        if (timers[state].event is None) == (timers[state].action is None):
            raise MachineError(f"{data['reason']}: timer on {state} needs exactly one of event or action")
    return Machine(
        reason=data["reason"], priority=data["priority"], initial=workflow["initial"], terminal=terminal,
        states=tuple(seen), transitions=tuple(transitions), timers=timers,
        tools_by_state={state: tuple(tools or ()) for state, tools in (data.get("tools_by_state") or {}).items()},
        on_entry=dict(workflow.get("on_entry") or {}), replies=dict(data.get("replies") or {}),
        form_kind=data.get("form"), window_hours=int(data.get("window_hours", 48)),
        extra={key: value for key, value in data.items()
               if key not in ("reason", "priority", "workflow", "tools_by_state", "replies", "form", "window_hours")})


def load_machine(path: Path) -> Machine:
    return parse_machine(yaml.safe_load(path.read_text(encoding="utf-8")))


@cache
def load_reasons(directory: Path = REASONS_DIR) -> dict[str, Machine]:
    machines = {}
    for path in sorted(directory.glob("*.yaml")):
        machine = load_machine(path)
        if machine.reason != path.stem:
            raise MachineError(f"{path.name} declares reason {machine.reason!r}")
        machines[machine.reason] = machine
    return machines


def check_machine(machine: Machine, guards: set[str] | frozenset[str], effects: set[str] | frozenset[str],
                  actions: set[str] | frozenset[str]) -> list[str]:
    """What is wrong with a machine, as data; empty when nothing is."""
    problems: list[str] = []
    name = machine.reason
    states = set(machine.states)
    if machine.priority not in ("SAFETY", "MONEY", "GENERAL"):
        problems.append(f"{name}: unknown priority {machine.priority}")
    if machine.initial in machine.terminal:
        problems.append(f"{name}: the initial state is terminal")
    if not machine.terminal or not machine.terminal <= states:
        problems.append(f"{name}: terminal states {sorted(machine.terminal - states)} are never reached")

    # Reachability from the initial state.
    reached, frontier = {machine.initial}, [machine.initial]
    while frontier:
        state = frontier.pop()
        for t in machine.transitions:
            if t.source == state and t.target not in reached:
                reached.add(t.target)
                frontier.append(t.target)
    for state in machine.states:
        if state not in reached:
            problems.append(f"{name}: state {state} is not reachable from {machine.initial}")

    for state in machine.states:
        exits = [t for t in machine.transitions if t.source == state]
        if state in machine.terminal:
            if exits:
                problems.append(f"{name}: terminal state {state} has a way out ({exits[0].event})")
        elif not exits:
            problems.append(f"{name}: non-terminal state {state} has no exit")

    # Every event has a declared, non-model source; every event a state waits on can arrive there.
    for t in machine.transitions:
        if t.event not in EVENTS:
            problems.append(f"{name}: event {t.event} is not in the event catalogue")
        elif not EVENTS[t.event] <= SOURCES:
            problems.append(f"{name}: event {t.event} has an unknown source")
        if t.guard is not None and t.guard not in guards:
            problems.append(f"{name}: guard {t.guard} is not registered")
        if t.effect is not None and t.effect not in effects:
            problems.append(f"{name}: effect {t.effect} is not registered")
        if t.effect in MONEY_EFFECTS and t.guard is None and t.event != "approved":
            problems.append(f"{name}: money effect {t.effect} on {t.source} --{t.event}--> without a guard "
                            "or an approval")
        if t.source == "remedy_pending" and t.target in machine.terminal:
            problems.append(f"{name}: {t.source} --{t.event}--> {t.target} leaves remedy_pending for a terminal state")
        if t.event in EVENTS and EVENTS[t.event] == {"tool_result"}:
            if not any(t.event == TOOLS.get(tool) for tool in machine.tools(t.source)):
                problems.append(f"{name}: {t.source} waits for {t.event}, but no tool offered there produces it")
        if t.event in EVENTS and EVENTS[t.event] == {"internal"} and machine.on_entry.get(t.source) != t.event:
            problems.append(f"{name}: {t.source} waits for internal event {t.event}, which is not emitted on entry")
    # A guarded set of transitions must end in an unguarded fallback, or the event can be ignored;
    # for internal events that would strand the workflow.
    for state, event in {(t.source, t.event) for t in machine.transitions}:
        options = machine.transitions_for(state, event)
        if EVENTS.get(event) == {"internal"} and options[-1].guard is not None:
            problems.append(f"{name}: internal event {event} in {state} has no unguarded fallback")
    for state, event in machine.on_entry.items():
        if state not in states:
            problems.append(f"{name}: on_entry names unknown state {state}")
        if not machine.transitions_for(state, event):
            problems.append(f"{name}: {state} emits {event} on entry but has no transition for it")
    for state, timer in machine.timers.items():
        if state not in states:
            problems.append(f"{name}: timer on unknown state {state}")
        if state in machine.terminal:
            problems.append(f"{name}: timer on terminal state {state}")
        if timer.event is not None and not machine.transitions_for(state, timer.event):
            problems.append(f"{name}: timer event {timer.event} on {state} has no transition")
        if timer.action is not None and timer.action not in actions:
            problems.append(f"{name}: timer action {timer.action} is not registered")
    for state, tools in machine.tools_by_state.items():
        if state not in states:
            problems.append(f"{name}: tools for unknown state {state}")
        for tool in tools:
            if tool not in TOOLS:
                problems.append(f"{name}: tool {tool} in {state} is not registered")
    for state in machine.replies:
        if state not in states:
            problems.append(f"{name}: reply for unknown state {state}")
    return problems
