"""The state-machine checks (Appendix D, P1): for each of the 13 reasons, every state is
reachable, every non-terminal state has an exit, and nothing the model writes moves the state."""

from dataclasses import replace

import pytest

from resolvelane.orchestrator.machine import EVENTS, SOURCES, TOOLS, Transition, check_machine, load_reasons
from resolvelane.orchestrator.rules import ACTIONS, EFFECTS, GUARDS

REASONS = ("where_is_my_order", "late", "never_arrived", "missing_items", "wrong_items", "quality_damage",
           "cancellation", "order_change", "courier_problem", "allergy_safety", "payment_question", "account",
           "human_request")
MACHINES = load_reasons()


def check(machine):
    return check_machine(machine, set(GUARDS), set(EFFECTS), set(ACTIONS))


def test_there_is_one_module_per_reason():
    assert sorted(MACHINES) == sorted(REASONS)


@pytest.mark.parametrize("reason", REASONS)
def test_machine_passes_the_checks(reason):
    assert check(MACHINES[reason]) == []


def test_no_event_comes_from_the_model():
    assert "model" not in SOURCES
    assert all(sources <= SOURCES and sources for sources in EVENTS.values())
    # A tool can only produce an event through its result, and only these do.
    assert {tool: event for tool, event in TOOLS.items() if event} == {"select_order": "order_identified",
                                                                      "get_charges": "charges_read"}


@pytest.mark.parametrize("reason", REASONS)
def test_every_event_a_machine_waits_for_has_a_non_model_source(reason):
    machine = MACHINES[reason]
    for event in machine.events:
        assert EVENTS[event] and "model" not in EVENTS[event], event


def test_money_path_reasons_pass_through_remedy_pending():
    """Every machine that issues money waits in remedy_pending for the effect's confirmation."""
    for machine in MACHINES.values():
        money = [t for t in machine.transitions if t.effect in ("issue_auto_remedy", "issue_remedy", "issue_void")]
        assert all(t.target == "remedy_pending" for t in money), machine.reason
        if money:
            confirmed = [t for t in machine.transitions if t.event == "effect_confirmed"]
            assert [(t.source, t.target) for t in confirmed] == [("remedy_pending", "remedy_issued")]


def test_no_terminal_from_remedy_pending():
    """Appendix D, P1: no transition leaves remedy_pending for a terminal state; the check rejects one."""
    for machine in MACHINES.values():
        assert not [t for t in machine.transitions if t.source == "remedy_pending" and t.target in machine.terminal]
    broken = MACHINES["missing_items"]
    broken = replace(broken, transitions=broken.transitions + (Transition("remedy_pending", "idle_timeout", "closed"),))
    assert any("leaves remedy_pending" in problem for problem in check(broken))


# --- the checks find what they claim to find ----------------------------------------------------

def _with(machine, *extra, drop=()):
    kept = tuple(t for t in machine.transitions if (t.source, t.event, t.target) not in drop)
    return replace(machine, transitions=kept + extra)


def test_the_check_finds_an_unreachable_state():
    machine = MACHINES["missing_items"]
    broken = _with(machine, drop={("identify_order", "order_identified", "collect_items")})
    assert any("collect_items is not reachable" in problem for problem in check(broken))


def test_the_check_finds_a_dead_end():
    machine = MACHINES["missing_items"]
    broken = replace(machine, states=machine.states + ("limbo",),
                     transitions=machine.transitions + (Transition("explained", "review_requested", "limbo"),))
    assert any("limbo has no exit" in problem for problem in check(broken))


def test_the_check_finds_a_way_out_of_a_terminal_state():
    broken = _with(MACHINES["missing_items"], Transition("closed", "customer_done", "explained"))
    assert any("terminal state closed has a way out" in problem for problem in check(broken))


def test_the_check_finds_an_unguarded_money_effect():
    broken = _with(MACHINES["missing_items"],
                   Transition("collect_items", "form_submitted", "remedy_pending", effect="issue_auto_remedy"))
    assert any("without a guard or an approval" in problem for problem in check(broken))


def test_the_check_finds_an_event_no_source_produces():
    broken = _with(MACHINES["missing_items"], Transition("collect_items", "model_says_done", "closed"))
    assert any("model_says_done is not in the event catalogue" in problem for problem in check(broken))


def test_the_check_finds_a_tool_result_event_without_its_tool():
    machine = MACHINES["payment_question"]
    tools = dict(machine.tools_by_state)
    tools["charges_requested"] = ("get_credit_balance",)
    assert any("no tool offered there produces it" in problem for problem in check(replace(machine, tools_by_state=tools)))


def test_the_check_finds_unregistered_names():
    broken = _with(MACHINES["missing_items"],
                   Transition("collect_items", "form_submitted", "closed", guard="model_agrees", effect="send_money"))
    problems = check(broken)
    assert any("guard model_agrees is not registered" in p for p in problems)
    assert any("effect send_money is not registered" in p for p in problems)


def test_star_means_non_terminal_states_only():
    from resolvelane.orchestrator.machine import parse_machine
    machine = parse_machine({"reason": "x", "priority": "GENERAL", "workflow": {
        "initial": "a", "terminal": ["done"],
        "transitions": [{"from": "a", "on": "customer_done", "to": "b"},
                        {"from": "*", "on": "staff_closed", "to": "done"}]}})
    assert sorted(t.source for t in machine.transitions if t.event == "staff_closed") == ["a", "b"]
