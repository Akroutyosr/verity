"""Conditional-edge functions. Pure functions of state, so they are trivial to unit test."""
from __future__ import annotations

from verity.agent.state import AgentState
from verity.config import settings


def route_after_understand(state: AgentState) -> str:
    intent = state.get("intent")
    if intent == "off_topic":
        return "respond"
    if intent == "ambiguous":
        return "clarify"
    return "match"


def route_after_match(state: AgentState) -> str:
    if state.get("clarification"):
        return "respond"
    return "retrieve_schema"


def route_after_validate(state: AgentState) -> str:
    if state.get("repair_stopped"):
        return "respond"
    if not state.get("validation_errors"):
        return "execute"
    if state.get("attempts", 0) < settings.max_repair_attempts:
        return "repair"
    return "respond"  # graceful failure


def route_after_execute(state: AgentState) -> str:
    if state.get("repair_stopped"):
        return "respond"
    if state.get("db_error"):
        if state.get("attempts", 0) < settings.max_repair_attempts:
            return "repair"
        return "respond"
    if not state.get("result"):
        return "respond"  # empty-result handling lives in respond (suggest broader filters)
    return "analyze"
