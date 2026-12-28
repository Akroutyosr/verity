from __future__ import annotations

import logging
import re
import time
import uuid
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import TypeAdapter, ValidationError

from verity.agent.runner import pending_interrupt, resume_question, run_question
from verity.api.models import (
    CONTRACT_VERSION,
    ApiResponse,
    AskRequest,
    Capabilities,
    ErrorResponse,
    HealthResponse,
    MetaDimension,
    MetaMetric,
    MetaResponse,
    ResumeRequest,
)
from verity.config import settings
from verity.semantic.loader import load_semantic_layer

logger = logging.getLogger(__name__)
_API_RESPONSE_ADAPTER = TypeAdapter(ApiResponse)

app = FastAPI(title="Verity")
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def _sanitize_pii_payload(
    payload: Any, layer: Any | None = None
) -> Any:
    """Recursively drop PII columns and redact email-pattern values before returning."""
    pii_names: set[str] = set()
    if layer is None:
        try:
            layer = load_semantic_layer(settings.semantic_layer)
        except Exception:  # noqa: BLE001 - still redact email patterns below
            layer = None
    if layer is not None:
        for table in layer.tables:
            for column in table.columns:
                if column.pii:
                    pii_names.add(column.name.casefold())
                    pii_names.add(column.name.replace("_", " ").casefold())

    def clean(value: Any) -> Any:
        if isinstance(value, dict):
            cleaned: dict[str, Any] = {}
            for key, item in value.items():
                key_text = str(key)
                key_norm = key_text.casefold()
                key_tail = key_norm.rsplit(".", 1)[-1]
                if (
                    key_norm in pii_names
                    or key_tail in pii_names
                    or key_norm.replace("_", " ") in pii_names
                ):
                    continue
                cleaned[key_text] = clean(item)
            return cleaned
        if isinstance(value, (list, tuple, set)):
            cleaned_list: list[Any] = []
            for item in value:
                if isinstance(item, str):
                    item_norm = item.casefold()
                    if (
                        item_norm in pii_names
                        or item_norm.replace("_", " ") in pii_names
                    ):
                        continue
                cleaned_list.append(clean(item))
            return cleaned_list
        if isinstance(value, str) and _EMAIL_RE.search(value):
            return _EMAIL_RE.sub("[redacted]", value)
        return value

    return clean(payload)


def _currency_from_unit(unit: str) -> str | None:
    text = (unit or "").strip()
    if len(text) == 3 and text.isalpha() and text.isupper():
        return text
    return None


def _validate_api_payload(payload: dict[str, Any]) -> dict[str, Any]:
    enriched = dict(payload)
    enriched.setdefault("contract_version", CONTRACT_VERSION)
    enriched.setdefault("notes", [])
    try:
        validated = _API_RESPONSE_ADAPTER.validate_python(enriched)
        return validated.model_dump()
    except ValidationError as exc:
        logger.error("API response failed contract v%s validation: %s", CONTRACT_VERSION, exc)
        return ErrorResponse(
            message=f"Internal response contract validation failed: {exc.error_count()} error(s).",
            notes=[f"contract_version={CONTRACT_VERSION}"],
        ).model_dump()


@app.get("/health", response_model=HealthResponse)
def health() -> dict:
    return HealthResponse(status="ok").model_dump()


@app.get("/meta", response_model=MetaResponse)
def meta() -> dict[str, Any]:
    """Return dataset metadata for UI clients without exposing PII columns."""
    layer = load_semantic_layer(settings.semantic_layer)
    examples = (
        list(layer.meta_example_questions)
        if layer.meta_example_questions
        else list(layer.example_questions[:6])
    )
    payload = MetaResponse(
        contract_version=CONTRACT_VERSION,
        notes=[],
        dataset=layer.name,
        description=layer.description,
        metrics=[
            MetaMetric(
                name=metric.name,
                label=metric.label or metric.name.replace("_", " ").title(),
                description=metric.description,
                unit=metric.unit,
                currency=_currency_from_unit(metric.unit),
            )
            for metric in layer.metrics
        ],
        dimensions=[
            MetaDimension(
                name=dimension.name,
                label=dimension.label or dimension.name.replace("_", " ").title(),
            )
            for dimension in layer.dimensions
        ],
        example_questions=examples,
        capabilities=Capabilities(),
    )
    return payload.model_dump()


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


def _raw_state_response(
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
    if state.get("dashboard_error"):
        return {
            "status": "error",
            "message": str(state["dashboard_error"]),
        }
    if state.get("dashboard_spec") is not None:
        return {
            "status": "dashboard",
            "spec": state["dashboard_spec"],
            "timings": _timings(state, elapsed),
            "thread_id": thread_id,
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
    coverage_notes = [str(n) for n in (state.get("coverage_notes") or [])]
    sql = state.get("sql")
    if not coverage_notes and rows and state.get("question"):
        try:
            from verity.agent.nodes import _question_coverage_notes

            layer = load_semantic_layer(settings.semantic_layer)
            coverage_notes = _question_coverage_notes(
                str(state.get("question") or ""), rows, str(sql or ""), layer
            )
        except Exception:  # noqa: BLE001 - coverage note is auxiliary
            coverage_notes = []
    notes = list(
        dict.fromkeys(
            [
                *(str(n) for n in coverage_notes),
                *analysis["notes"],
            ]
        )
    )
    facts = list(analysis["facts"])
    executed_sql = state.get("executed_sql")
    row_cap = state.get("row_cap", settings.max_rows)
    repairs = list(state.get("repairs") or [])
    return {
        "status": "answer",
        "answer": state.get("answer", ""),
        "summary": state.get("summary"),
        "sql": sql,
        "executed_sql": executed_sql,
        "row_cap": row_cap,
        "repairs": repairs,
        "sql_path": state.get("sql_path"),
        "rows": rows,
        "display_rows": state.get("display_rows") or [],
        "columns": columns,
        "facts": facts,
        "notes": notes,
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


def _state_response(
    state: dict[str, Any],
    thread_id: str,
    elapsed: float,
) -> dict[str, Any]:
    sanitized = _sanitize_pii_payload(_raw_state_response(state, thread_id, elapsed))
    return _validate_api_payload(sanitized)


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    thread_id = request.thread_id or uuid.uuid4().hex
    started = time.perf_counter()
    try:
        state = run_question(request.question, thread_id)
    except Exception as exc:  # noqa: BLE001 - API returns a structured error
        return _validate_api_payload({"status": "error", "message": str(exc)})
    return _state_response(state, thread_id, time.perf_counter() - started)


@app.post("/dashboard")
def dashboard(request: AskRequest) -> dict:
    thread_id = request.thread_id or uuid.uuid4().hex
    started = time.perf_counter()
    try:
        state = run_question(request.question, thread_id, force_dashboard=True)
    except Exception as exc:  # noqa: BLE001 - API returns a structured error
        return _validate_api_payload({"status": "error", "message": str(exc)})
    return _state_response(state, thread_id, time.perf_counter() - started)


@app.post("/resume")
def resume(request: ResumeRequest) -> dict:
    started = time.perf_counter()
    try:
        state = resume_question(request.answer, request.thread_id)
    except Exception as exc:  # noqa: BLE001 - API returns a structured error
        return _validate_api_payload({"status": "error", "message": str(exc)})
    return _state_response(state, request.thread_id, time.perf_counter() - started)
