"""Conditional-edge functions. Pure functions of state, so they are trivial to unit test."""
from __future__ import annotations

from langgraph.types import Send

from verity.agent.state import AgentState
from verity.config import settings


def route_after_understand(state: AgentState) -> str:
    if state.get("budget_exceeded"):
        return "respond"
    intent = state.get("intent")
    if intent == "off_topic":
        return "respond"
    if intent == "ambiguous":
        if int(state.get("clarification_round") or 0) >= 1:
            return "respond"
        return "clarify"
    return "match"


def route_after_clarify(state: AgentState) -> str:
    return "match"


def route_after_match(state: AgentState) -> str:
    target = "dashboard_planner" if state.get("mode") == "dashboard" else "retrieve_schema"
    if int(state.get("clarification_round") or 0) >= 1:
        return target
    if state.get("clarification_payload") or state.get("clarification"):
        return "clarify"
    return target


def route_after_dashboard_planner(state: AgentState) -> list[Send] | str:
    if int(state.get("clarification_round") or 0) < 1 and (
        state.get("clarification_payload") or state.get("clarification")
    ):
        return "clarify"
    panels = state.get("dashboard_plan") or []
    if not panels:
        return "respond"
    meta = state.get("dashboard_plan_meta") or {}
    plan_id = meta.get("plan_id")
    panel_timeout_s = meta.get("panel_timeout_s")
    direction_pref = meta.get("direction_preference")
    return [
        Send(
            "execute_panel",
            {
                "panel": {
                    **dict(panel),
                    "plan_id": plan_id,
                    "panel_timeout_s": panel_timeout_s,
                    "direction_preference": direction_pref,
                }
            },
        )
        for panel in panels
    ]


def route_after_validate(state: AgentState) -> str:
    if state.get("budget_exceeded"):
        return "respond"
    if state.get("repair_stopped"):
        return "respond"
    if not state.get("validation_errors"):
        return "execute"
    if state.get("attempts", 0) < settings.max_repair_attempts:
        return "repair"
    return "respond"  # graceful failure


def route_after_execute(state: AgentState) -> str:
    if state.get("budget_exceeded"):
        return "respond"
    if state.get("repair_stopped"):
        return "respond"
    if state.get("validation_errors"):
        if state.get("attempts", 0) < settings.max_repair_attempts:
            return "repair"
        return "respond"
    if state.get("db_error"):
        if state.get("attempts", 0) < settings.max_repair_attempts:
            return "repair"
        return "respond"
    if not state.get("result"):
        return "respond"  # empty-result handling lives in respond (suggest broader filters)
    return "analyze"
