"""The shared notepad. Every node reads from and writes to this typed state."""
from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph.message import add_messages

Intent = Literal["data", "off_topic", "ambiguous"]
Mode = Literal["qa", "verify", "dashboard"]


class AgentState(TypedDict, total=False):
    # conversation
    messages: Annotated[list, add_messages]
    question: str
    mode: Mode
    intent: Intent
    # understanding / matching
    parsed: dict[str, Any]            # metrics, dimensions, filters, time range
    clarification: str | None         # question to ask the human (used with interrupt())
    resolved_entities: dict[str, str]  # "America" -> "United States"
    match_path: Literal["code", "llm"]
    entity_role: Literal["start", "end", "both"]
    required_constraints: list[dict[str, Any]]
    categorical_values: dict[str, list[str]]
    schema_context: str
    # SQL lifecycle
    sql_raw: str
    sql: str
    validation_errors: list[str]
    attempts: int
    repair_stopped: bool
    attempt_history: list[dict[str, Any]]  # per failed attempt: sql, error, error_class
    result: list[dict[str, Any]] | None
    db_error: str | None
    # analytics + dashboard (fan-out nodes append to panel_results via the reducer)
    dashboard_plan: list[dict[str, Any]]
    panel_results: Annotated[list[dict[str, Any]], operator.add]
    computed_facts: dict[str, Any]
    insights: list[dict[str, Any]]
    recommendations: list[dict[str, Any]]
    dashboard_spec: dict[str, Any] | None
    # usage
    llm_usage: Annotated[list[dict[str, Any]], operator.add]
    # output
    answer: str
