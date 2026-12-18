"""Node implementations. Currently STUBS: each Step prompt in docs/prompts/ fills these in.

Rule of thumb: a node is either 'model' (LLM call), 'code' (pure Python), or 'db'.
Keep that label in the docstring; it feeds the architecture diagram and the cost report.
"""
from __future__ import annotations

from verity.agent.state import AgentState
from verity.config import settings
from verity.sql.validator import validate_sql


def understand(state: AgentState) -> dict:
    """[model] classify intent and extract metrics/dimensions/filters/time range."""
    return {"intent": "data", "parsed": {}, "attempts": 0}


def clarify(state: AgentState) -> dict:
    """[code] pauses with interrupt() to ask the human a question. (Step 5)"""
    return {}


def match(state: AgentState) -> dict:
    """[model+code] resolve entity mentions to exact database values. (Step 2)"""
    return {"resolved_entities": {}}


def retrieve_schema(state: AgentState) -> dict:
    """[code] pick only the relevant tables/columns/metric definitions. (Step 5)"""
    return {"schema_context": ""}


def generate_sql(state: AgentState) -> dict:
    """[model] write SQL using ONLY semantic-layer metrics and the retrieved schema. (Step 3)"""
    return {"sql": "SELECT 1"}


def validate(state: AgentState) -> dict:
    """[code] safety gate. Uses the real validator already."""
    from verity.semantic.loader import load_semantic_layer

    layer = load_semantic_layer(settings.semantic_layer)
    res = validate_sql(state.get("sql", ""), layer.table_names(), settings.max_rows)
    return {"validation_errors": res.errors, "sql": res.sql if res.ok else state.get("sql", "")}


def repair(state: AgentState) -> dict:
    """[model] fix the SQL given validation_errors / db_error. Bounded by attempts. (Step 4)"""
    return {"attempts": state.get("attempts", 0) + 1}


def execute(state: AgentState) -> dict:
    """[db] run on the read-only connection with timeout and row cap. (Step 3)"""
    return {"result": [], "db_error": None}


def analyze(state: AgentState) -> dict:
    """[code] deltas, drivers, anomalies, distributions. No LLM. (Step 6)"""
    return {"computed_facts": {}}


def respond(state: AgentState) -> dict:
    """[code+model] code builds table/chart; model narrates only what it is handed. (Step 3)"""
    return {"answer": "stub"}
