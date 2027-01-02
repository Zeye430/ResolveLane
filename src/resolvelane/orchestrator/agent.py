"""The workflow agent's tools, limited to the workflow's state (DESIGN §2.3, Appendix A9).

The model sees only the tools of its workflow's current state, and its words never move a state:
a tool that answers from records may produce an event (``select_order`` → ``order_identified``,
``get_charges`` → ``charges_read``), and only that event, checked again at commit, moves the
workflow. A call to a tool the state does not offer is refused and counted.

P1 has no model writing replies: the reply is the state's template. A scripted agent stands in
for the model (``RESOLVELANE_WORKFLOW_AGENT=scripted``), the way the P4/P5 agent will call tools;
tests also use hostile scripts to show that nothing it says moves a state.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Protocol

from resolvelane import metrics
from resolvelane.domain.workflow import Event, Workflow, event_id_for
from resolvelane.orchestrator.machine import TOOLS

logger = logging.getLogger("resolvelane.orchestrator.agent")

RECENT = timedelta(hours=48)


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ToolResult:
    name: str
    ok: bool
    data: dict | None = None
    error: str | None = None
    event: Event | None = None          # the workflow event the result produces, if any


@dataclass(frozen=True)
class AgentView:
    """What the agent is shown for one workflow: the message, the state and its tools, results so far."""
    message: str
    reason: str
    state: str
    tools: tuple[str, ...]
    order_hint: str | None
    results: tuple[ToolResult, ...] = ()


class WorkflowAgent(Protocol):
    def next_calls(self, view: AgentView) -> Sequence[ToolCall] | str: ...


class ToolBox:
    """The tools for one workflow in one turn. Reads go to records (the order projection, the
    case); nothing here writes. ``turn_id`` makes the event IDs of a retried turn the same."""

    def __init__(self, orchestrator, customer_id: str, workflow: Workflow, turn_id: str):
        self.orchestrator = orchestrator
        self.customer_id = customer_id
        self.workflow = workflow
        self.turn_id = turn_id
        self.human_requested = False

    @property
    def allowed(self) -> tuple[str, ...]:
        return self.orchestrator.machine(self.workflow.reason).tools(self.workflow.state)

    def call(self, call: ToolCall) -> ToolResult:
        if call.name not in self.allowed:
            metrics.TOOLS_REFUSED.labels(self.workflow.reason, call.name).inc()
            logger.info("tool_refused workflow=%s state=%s tool=%s", self.workflow.key, self.workflow.state,
                        call.name)
            return ToolResult(call.name, False, error="not_offered")
        try:
            return getattr(self, f"_{call.name}")(**call.args)
        except TypeError:
            return ToolResult(call.name, False, error="bad_arguments")

    # --- the tools ---------------------------------------------------------------------------

    def _own_order(self, order_id: str | None):
        if not order_id:
            return None
        row = self.orchestrator.workflows.order_status(str(order_id))
        return row if row is not None and row.customer_id == self.customer_id else None

    def _event(self, tool: str, kind: str, payload: dict) -> Event:
        return Event(kind, "tool_result", event_id_for("tool", self.workflow.case_id, self.turn_id,
                                                        self.workflow.reason, tool), payload, actor="agent")

    def _get_recent_orders(self) -> ToolResult:
        now = self.orchestrator.cases.clock()
        rows = [row for row in self.orchestrator.workflows.orders_for_customer(self.customer_id)
                if now - row.source_ts <= RECENT]
        return ToolResult("get_recent_orders", True, {"orders": [
            {"order_id": row.order_id, "stage": row.stage, "total_minor": row.snapshot.get("total_minor")}
            for row in rows]})

    def _select_order(self, order_id: str) -> ToolResult:
        row = self._own_order(order_id)
        if row is None:
            return ToolResult("select_order", False, error="not_found")
        return ToolResult("select_order", True, {"order_id": row.order_id, "stage": row.stage},
                          event=self._event("select_order", TOOLS["select_order"], {"order_id": row.order_id}))

    def _get_order_status(self, order_id: str | None = None) -> ToolResult:
        row = self._own_order(order_id or self.workflow.order_id)
        if row is None:
            return ToolResult("get_order_status", False, error="not_found")
        snapshot = row.snapshot
        return ToolResult("get_order_status", True, {"order_id": row.order_id, "stage": row.stage,
                                                     "estimated_delivery_at": snapshot.get("estimated_delivery_at"),
                                                     "as_of": row.source_ts.isoformat()})

    def _get_order_items(self) -> ToolResult:
        row = self._own_order(self.workflow.order_id)
        if row is None:
            return ToolResult("get_order_items", False, error="no_order")
        return ToolResult("get_order_items", True, {"items": [
            {"item_id": item["item_id"], "name": item.get("name"), "quantity": item.get("quantity")}
            for item in row.snapshot.get("items", [])]})

    def _open_claim_form(self) -> ToolResult:
        machine = self.orchestrator.machine(self.workflow.reason)
        if self.workflow.order_id is None or machine.form_kind is None:
            return ToolResult("open_claim_form", False, error="no_form")
        return ToolResult("open_claim_form", True, {"form": machine.form_kind, "order_id": self.workflow.order_id,
                                                    "reason": self.workflow.reason,
                                                    "instance": self.workflow.instance})

    def _offer_cancel(self) -> ToolResult:
        return ToolResult("offer_cancel", True, {"action": "cancel", "order_id": self.workflow.order_id})

    def _offer_change(self, change: dict | None = None) -> ToolResult:
        return ToolResult("offer_change", True, {"action": "confirm_change", "order_id": self.workflow.order_id,
                                                 "change": dict(change or {})})

    def _search_help_center(self, query: str = "") -> ToolResult:
        # P4 grounds replies in help-center passages; P1 replies are the state templates.
        return ToolResult("search_help_center", True, {"query": query, "passages": []})

    def _get_case_status(self) -> ToolResult:
        return ToolResult("get_case_status", True, {"reason": self.workflow.reason, "state": self.workflow.state})

    def _get_charges(self) -> ToolResult:
        row = self._own_order(self.workflow.order_id)
        payment = (row.snapshot.get("payment") or {}) if row is not None else {}
        if row is None or payment.get("amount_minor") is None:
            return ToolResult("get_charges", False, error="no_charge")   # nothing read: no charges_read
        data = {"order_id": row.order_id, "payment": payment}
        return ToolResult("get_charges", True, data, event=self._event("get_charges", TOOLS["get_charges"], data))

    def _get_credit_balance(self) -> ToolResult:
        # P2: the wallet ledger. Until then the balance is unknown and the agent says so.
        return ToolResult("get_credit_balance", True, {"balance_minor": None})

    def _request_human(self) -> ToolResult:
        self.human_requested = True   # the owner changes at commit (Appendix A5), never a state
        return ToolResult("request_human", True, {"requested": True})


class ScriptedAgent:
    """A deterministic stand-in for the model: it calls the state's tools the way a careful agent
    would. It identifies the order only when that is unambiguous (the order the customer named,
    or the one recent order), and never calls a tool its state does not offer."""

    def next_calls(self, view: AgentView) -> Sequence[ToolCall]:
        called = {result.name for result in view.results}
        offered = [name for name in view.tools if name not in called]
        calls: list[ToolCall] = []
        if "select_order" in offered:
            if view.order_hint:
                return [ToolCall("select_order", {"order_id": view.order_hint})]
            recent = next((result for result in view.results if result.name == "get_recent_orders"), None)
            if recent is None and "get_recent_orders" in offered:
                return [ToolCall("get_recent_orders")]
            orders = (recent.data or {}).get("orders", []) if recent and recent.ok else []
            if len(orders) == 1:
                return [ToolCall("select_order", {"order_id": orders[0]["order_id"]})]
            return []                       # ask the customer which order (the state's reply)
        for name in ("get_order_status", "get_order_items", "open_claim_form", "get_charges", "offer_cancel"):
            if name in offered:
                calls.append(ToolCall(name))
        return calls


def load_workflow_agent(name: str) -> WorkflowAgent | None:
    return ScriptedAgent() if name == "scripted" else None

