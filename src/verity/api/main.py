from __future__ import annotations

import time
import uuid
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from verity.agent.runner import pending_interrupt, resume_question, run_question
from verity.config import settings
from verity.semantic.loader import load_semantic_layer

app = FastAPI(title="Verity")
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str
    thread_id: str | None = None


class ResumeRequest(BaseModel):
    thread_id: str
    answer: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/meta")
def meta() -> dict[str, Any]:
    """Return dataset metadata for UI clients without exposing PII columns."""
    layer = load_semantic_layer(settings.semantic_layer)
    return {
        "dataset": layer.name,
        "description": layer.description,
        "metrics": [
            {"name": metric.name, "description": metric.description, "unit": metric.unit}
            for metric in layer.metrics
        ],
        "dimensions": [dimension.name for dimension in layer.dimensions],
        "example_questions": list(layer.example_questions),
    }


def _timings(state: dict[str, Any], elapsed: float) -> dict[str, int]:
    llm_s = 0.0
    for usage in state.get("llm_usage") or []:
        try:
            llm_s += float(usage.get("latency_s") or 0.0)
        except (TypeError, ValueError, AttributeError):
            continue
    return {
        "total_ms": round(elapsed * 1000),
        "llm_ms": round(llm_s * 1000),
    }


def _analysis_payload(computed: dict[str, Any]) -> dict[str, Any]:
    facts: list[dict[str, Any]] = []
    for index, raw in enumerate(computed.get("facts") or [], start=1):
        if not isinstance(raw, dict):
            continue
        fact = dict(raw)
        fact.setdefault("id", f"fact_{index}")
        fact.setdefault("label", f"{fact['id']}: {fact.get('value')}")
        fact.setdefault("value", None)
        if fact.get("unit") is None:
            fact["unit"] = ""
        direction = fact.get("direction")
        if direction not in {"up", "down", "flat"}:
            value = fact.get("value")
            try:
                number = float(value) if value is not None else 0.0
            except (TypeError, ValueError):
                number = 0.0
            if isinstance(direction, str) and direction.lower() in {
                "spike", "increase", "positive", "rise", "higher"
            }:
                direction = "up"
            elif isinstance(direction, str) and direction.lower() in {
                "dip", "decrease", "negative", "drop", "fall", "lower"
            }:
                direction = "down"
            else:
                direction = "up" if number > 0 else "down" if number < 0 else "flat"
        fact["direction"] = direction
        evidence = fact.get("evidence")
        if not isinstance(evidence, dict):
            evidence = {}
        evidence.setdefault("tool", "analyze")
        fact["evidence"] = evidence
        facts.append(fact)
    return {
        "facts": facts,
        "charts": list(computed.get("charts") or []),
        "notes": [str(note) for note in (computed.get("notes") or [])],
        "tools": list(computed.get("tools") or []),
    }


def _state_response(
    state: dict[str, Any],
    thread_id: str,
    elapsed: float,
) -> dict[str, Any]:
    interrupt_payload = pending_interrupt(state)
    if interrupt_payload is not None:
        return {
            "status": "needs_input",
            "question": str(interrupt_payload.get("question") or ""),
            "options": list(interrupt_payload.get("options") or []),
            "kind": str(interrupt_payload.get("kind") or "clarify"),
            "thread_id": thread_id,
        }
    if state.get("intent") == "off_topic":
        return {
            "status": "refused",
            "reason": state.get("answer") or "I only answer analytics questions about this dataset.",
        }
    if state.get("validation_errors") or state.get("db_error"):
        message = state.get("answer") or ""
        if not message:
            errors = [str(e) for e in state.get("validation_errors") or [] if e]
            if state.get("db_error"):
                errors.append(str(state["db_error"]))
            message = "; ".join(errors) or "The query failed."
        return {"status": "error", "message": message}

    rows = state.get("result")
    if rows is None:
        return {"status": "error", "message": state.get("answer") or "No result was produced."}
    columns = list(rows[0].keys()) if rows and isinstance(rows[0], dict) else []
    computed = state.get("computed_facts")
    if not isinstance(computed, dict):
        computed = {}
    analysis = _analysis_payload(computed)
    facts = list(analysis["facts"])
    sql = state.get("sql")
    executed_sql = state.get("executed_sql")
    row_cap = state.get("row_cap", settings.max_rows)
    repairs = list(state.get("repairs") or [])
    return {
        "status": "answer",
        "answer": state.get("answer", ""),
        "sql": sql,
        "executed_sql": executed_sql,
        "row_cap": row_cap,
        "repairs": repairs,
        "sql_path": state.get("sql_path"),
        "rows": rows,
        "display_rows": state.get("display_rows") or [],
        "columns": columns,
        "facts": facts,
        "analysis": analysis,
        "thread_id": thread_id,
        "timings": _timings(state, elapsed),
        "receipts": {
            "sql": sql,
            "executed_sql": executed_sql,
            "row_cap": row_cap,
            "repairs": repairs,
        },
    }


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    thread_id = request.thread_id or uuid.uuid4().hex
    started = time.perf_counter()
    try:
        state = run_question(request.question, thread_id)
    except Exception as exc:  # noqa: BLE001 - API returns a structured error
        return {"status": "error", "message": str(exc)}
    return _state_response(state, thread_id, time.perf_counter() - started)


@app.post("/resume")
def resume(request: ResumeRequest) -> dict:
    started = time.perf_counter()
    try:
        state = resume_question(request.answer, request.thread_id)
    except Exception as exc:  # noqa: BLE001 - API returns a structured error
        return {"status": "error", "message": str(exc)}
    return _state_response(state, request.thread_id, time.perf_counter() - started)
