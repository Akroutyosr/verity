"""The shared notepad. Every node reads from and writes to this typed state."""
from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph.message import add_messages

Intent = Literal["data", "off_topic", "ambiguous"]
Mode = Literal["qa", "verify", "dashboard"]


class UsageUpdate(list):
    """Marks an llm_usage update that starts a new turn and replaces prior usage."""

    reset = True


def merge_llm_usage(
    current: list[dict[str, Any]] | None,
    update: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    update_list = list(update or [])
    if isinstance(update, UsageUpdate) or getattr(update, "reset", False):
        return update_list
    return [*(current or []), *update_list]


class AgentState(TypedDict, total=False):
    # conversation
    messages: Annotated[list, add_messages]
    question: str
    mode: Mode
    force_dashboard: bool
    intent: Intent
    refusal_reason: str | None
    coverage_notes: list[str]
    # understanding / matching
    parsed: dict[str, Any]            # metrics, dimensions, filters, time range
    clarification: str | None         # question to ask the human (used with interrupt())
    clarification_payload: dict[str, Any] | None
    clarification_context: dict[str, Any] | None
    clarification_resolution: dict[str, str] | None
    clarification_answer: str | None
    clarification_round: int
    followup: dict[str, Any] | None
    last_request: dict[str, Any] | None
    resolved_entities: dict[str, str]  # "America" -> "United States"
    match_path: Literal["code", "llm"]
    entity_role: Literal["start", "end", "both"]
    required_constraints: list[dict[str, Any]]
    categorical_values: dict[str, list[str]]
    schema_context: str
    # SQL lifecycle
    sql_raw: str
    sql: str
    executed_sql: str
    row_cap: int
    sql_path: Literal["builder", "llm", "repaired"]
    repairs: list[dict[str, Any]]
    question_started_at: float
    budget_exceeded: bool
    display_rows: list[dict[str, Any]]
    validation_errors: list[str]
    attempts: int
    repair_stopped: bool
    attempt_history: list[dict[str, Any]]  # per failed attempt: sql, error, error_class
    result: list[dict[str, Any]] | None
    db_error: str | None
    reconciliation_error: str | None
    # analytics + dashboard (fan-out nodes append to panel_results via the reducer)
    dashboard_plan: list[dict[str, Any]]
    dashboard_plan_meta: dict[str, Any]
    panel: dict[str, Any]
    panel_results: Annotated[list[dict[str, Any]], operator.add]
    computed_facts: dict[str, Any]
    insights: list[dict[str, Any]]
    recommendations: list[dict[str, Any]]
    dashboard_spec: dict[str, Any] | None
    dashboard_error: str | None
    # usage
    llm_usage: Annotated[list[dict[str, Any]], merge_llm_usage]
    # output
    summary: str | None
    answer: str
