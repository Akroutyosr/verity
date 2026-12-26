"""Code-first dashboard planner. Pure Python, zero LLM calls."""
from __future__ import annotations

import re
import time
import uuid
from datetime import date, datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field

from verity.config import settings
from verity.dashboard.spec import MAX_PANELS, PanelType
from verity.db.connection import connect_readonly, execute_readonly
from verity.resolve.constraints import extract_breakdown_constraints, extract_time_constraints
from verity.semantic.schema import Dimension, Metric, SemanticLayer
from verity.sql.validator import validate_sql

DashboardTemplate = Literal["overview", "diagnose", "compare"]

_DASHBOARD_CUE_RE = re.compile(
    r"(?:\b(?:"
    r"dashboard|"
    r"overview|"
    r"how\s+(?:are\s+we|we\s+are)\s+doing|"
    r"how\s+(?:is|are)\s+.+?\s+(?:doing|performing|performed)|"
    r"performance|performed|performing|"
    r"monitor|monitoring|"
    r"keep\s+an\s+eye\s+on|"
    r"diagnose|"
    r"why|"
    r"what\s+(?:drove|caused|explains?)|"
    r"what\s+is\s+(?:driving|behind)|"
    r"what\s+should\s+we\s+do|"
    r"compare|comparison|"
    r"breakdown\s+of|"
    r"driver|drivers|"
    r"explain\s+(?:the|why)|"
    r"understand\s+how"
    r")\b|\bhow\b.+?\bcompare\s+with\b)",
    re.IGNORECASE,
)

_DIAGNOSE_CUE_RE = re.compile(
    r"\b(?:"
    r"why|"
    r"diagnose|"
    r"what\s+(?:drove|caused|explains?)|"
    r"what\s+is\s+(?:driving|behind)|"
    r"what\s+should\s+we\s+do|"
    r"driver|drivers|"
    r"explain\s+(?:the|why)|"
    r"reason\s+for"
    r")\b",
    re.IGNORECASE,
)

_COMPARE_CUE_RE = re.compile(
    r"\b(?:compare|comparison|versus|vs\.?)\b",
    re.IGNORECASE,
)

_VERIFY_CUE_RE = re.compile(
    r"^\s*(?:verify|check\s+(?:if|whether)|validate|confirm\s+that)\b",
    re.IGNORECASE,
)

_TIME_GRAIN_NAMES = {"hour", "day", "date", "week", "month", "quarter", "year"}


def _is_breakdown_dimension(layer: SemanticLayer, dim: Dimension) -> bool:
    if dim.role == "end" or not dim.resolvable:
        return False
    col = dim.column.lower()
    table = dim.table.lower()
    if table == layer.time_table.lower() and col == layer.time_column.lower():
        return False
    return col not in _TIME_GRAIN_NAMES and not col.endswith(("_id", "_at", "_date"))

_COMPARE_SPLIT_RE = re.compile(
    r"\b(?:vs\.?|versus|compared\s+to|compared\s+with)\b",
    re.IGNORECASE,
)
_YEAR_TOKEN_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_DOWN_WORD_RE = re.compile(
    r"\b(?:drop|dropped|decline|declined|fall|fell|decrease|decreased|down|lower|dip|dipped|reduced?)\b",
    re.IGNORECASE,
)
_UP_WORD_RE = re.compile(
    r"\b(?:rise|rose|increase|increased|grow|grew|up|higher|spike|spiked|jump|jumped|surge|surged)\b",
    re.IGNORECASE,
)


class PlanPanel(BaseModel):
    id: int
    type: PanelType
    title: str
    mode: Literal[
        "kpi",
        "trend",
        "breakdown",
        "waterfall",
        "fx_waterfall",
        "volume_basket",
        "delta_table",
        "table",
        "compare_kpi",
        "compare_bar",
        "compare_table",
    ]
    metrics: list[str] = Field(default_factory=list)
    by: str | None = None
    grain: str | None = None
    limit: int | None = None
    window: dict[str, Any] | None = None
    previous_window: dict[str, Any] | None = None
    base_constraints: list[dict[str, Any]] = Field(default_factory=list)
    candidate_dimensions: list[str] = Field(default_factory=list)
    decomposition: dict[str, Any] | None = None
    rank_index: int = 0
    question: str = ""


def is_dashboard_question(question: str) -> bool:
    """Return True when the question matches a dashboard template cue."""
    return bool(_DASHBOARD_CUE_RE.search(question or ""))


dashboard_cue = is_dashboard_question


def detect_mode(question: str, *, dashboard_routing: bool | None = None) -> Literal["qa", "verify", "dashboard"]:
    """Classify question mode into qa, verify, or dashboard."""
    routing_enabled = settings.dashboard_routing if dashboard_routing is None else dashboard_routing
    if routing_enabled and is_dashboard_question(question):
        return "dashboard"
    if _VERIFY_CUE_RE.search(question or ""):
        return "verify"
    return "qa"


def select_template(question: str) -> DashboardTemplate:
    """Pick the dashboard template deterministically from question cues."""
    if _DIAGNOSE_CUE_RE.search(question or ""):
        return "diagnose"
    if _COMPARE_CUE_RE.search(question or ""):
        return "compare"
    return "overview"


def format_window_label(start_d: date, end_excl_d: date) -> str:
    """Format a half-open [start_d, end_excl_d) window cleanly (e.g. 'May-June 2025')."""
    if end_excl_d <= start_d:
        return start_d.isoformat()
    end_incl = end_excl_d - timedelta(days=1)
    if start_d.day == 1 and end_excl_d.day == 1:
        if start_d.year == end_incl.year and start_d.month == 1 and end_incl.month == 12:
            return str(start_d.year)
        if start_d.year == end_incl.year and start_d.month == end_incl.month:
            return start_d.strftime("%B %Y")
        if start_d.year == end_incl.year:
            return f"{start_d.strftime('%B')}-{end_incl.strftime('%B')} {start_d.year}"
        return f"{start_d.strftime('%B %Y')}-{end_incl.strftime('%B %Y')}"
    return f"{start_d.isoformat()} to {end_incl.isoformat()}"


def previous_comparable_window(current: dict[str, Any]) -> dict[str, Any] | None:
    """Return the immediately preceding comparable window (matches why-flow logic)."""
    try:
        start = datetime.fromisoformat(str(current.get("start"))[:10])
        end = datetime.fromisoformat(str(current.get("end"))[:10])
    except (TypeError, ValueError):
        return None
    duration = end - start
    if duration <= timedelta(0):
        return None
    if start.day == 1 and end.day == 1:
        months = (end.year - start.year) * 12 + (end.month - start.month)
        if months >= 1:
            total = start.year * 12 + (start.month - 1) - months
            prior_start = date(total // 12, total % 12 + 1, 1)
            prior_end = start.date()
        else:
            prior_start = (start - duration).date()
            prior_end = start.date()
    else:
        prior_start = (start - duration).date()
        prior_end = start.date()

    prior: dict[str, Any] = {
        "kind": "time",
        "start": prior_start.isoformat(),
        "end": prior_end.isoformat(),
        "label": format_window_label(prior_start, prior_end),
    }
    if current.get("table"):
        prior["table"] = current["table"]
    if current.get("column"):
        prior["column"] = current["column"]
    return prior


def _window_days(window: dict[str, Any] | None) -> int:
    if not window:
        return 365
    try:
        start = datetime.fromisoformat(str(window.get("start"))[:10])
        end = datetime.fromisoformat(str(window.get("end"))[:10])
        return max(1, (end - start).days)
    except (TypeError, ValueError):
        return 365


def _combined_window(
    current: dict[str, Any] | None,
    previous: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if current is None:
        return None
    if previous is None:
        return dict(current)
    starts = [str(w.get("start") or "") for w in (current, previous) if w.get("start")]
    ends = [str(w.get("end") or "") for w in (current, previous) if w.get("end")]
    combined = dict(current)
    if starts:
        combined["start"] = min(starts)
    if ends:
        combined["end"] = max(ends)
    combined.pop("label", None)
    return combined


def _trend_grain(window: dict[str, Any] | None) -> str:
    days = _window_days(window)
    day_max = int(getattr(settings, "dashboard_trend_day_max_days", 62))
    week_max = int(getattr(settings, "dashboard_trend_week_max_days", 180))
    if days <= day_max:
        return "day"
    if days <= week_max:
        return "week"
    return "month"


def _extract_compare_windows(
    question: str,
    layer: SemanticLayer,
    parsed: dict[str, Any],
    existing_time: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Resolve two windows for compare questions by reusing extract_time_constraints."""
    if len(existing_time) >= 2:
        # Order chronologically: later window is current, earlier is comparison.
        ordered = sorted(existing_time[:2], key=lambda c: str(c.get("start") or ""))
        return dict(ordered[1]), dict(ordered[0])

    # Split on explicit comparison markers (e.g. "2024 vs 2025", "Q1 2025 vs Q2 2025").
    db_path = getattr(settings, "db_path", None)
    parts = _COMPARE_SPLIT_RE.split(question or "", maxsplit=1)
    if len(parts) == 2:
        left_tc = extract_time_constraints(parts[0], layer, parsed, db_path=db_path)
        right_tc = extract_time_constraints(parts[1], layer, parsed, db_path=db_path)
        if left_tc and right_tc:
            pair = sorted([left_tc[-1], right_tc[0]], key=lambda c: str(c.get("start") or ""))
            return dict(pair[1]), dict(pair[0])

    # Fallback: two distinct year mentions in a compare question (e.g. "compare 2024 and 2025").
    years = list(dict.fromkeys(_YEAR_TOKEN_RE.findall(question or "")))
    if len(years) >= 2:
        tc_a = extract_time_constraints(years[0], layer, parsed, db_path=db_path)
        tc_b = extract_time_constraints(years[1], layer, parsed, db_path=db_path)
        if tc_a and tc_b:
            pair = sorted([tc_a[0], tc_b[0]], key=lambda c: str(c.get("start") or ""))
            return dict(pair[1]), dict(pair[0])

    if len(existing_time) == 1:
        current = dict(existing_time[0])
        previous = previous_comparable_window(current)
        if previous is not None:
            return current, previous
    return None


def _metric_label(layer: SemanticLayer, name: str) -> str:
    metric = layer.metric(name)
    if metric is not None and metric.label:
        return metric.label
    return name.replace("_", " ").title()


def _dimension_by_name(layer: SemanticLayer, name: str) -> Dimension | None:
    return next((d for d in layer.dimensions if d.name == name), None)


def _metric_by_name(layer: SemanticLayer, name: str) -> Metric | None:
    return layer.metric(name)


def _ordered_candidate_dimensions(
    layer: SemanticLayer,
    *,
    excluded: set[tuple[str, str]] | None = None,
    limit: int | None = None,
) -> list[str]:
    excluded = excluded or set()
    preferred = list(layer.dashboard.default_dimensions)
    seen: set[str] = set()
    candidates: list[str] = []

    def consider(dim: Dimension) -> None:
        if dim.name in seen:
            return
        if not _is_breakdown_dimension(layer, dim):
            return
        if (dim.table.lower(), dim.column.lower()) in excluded:
            return
        seen.add(dim.name)
        candidates.append(dim.name)

    for name in preferred:
        dim = _dimension_by_name(layer, name)
        if dim is not None:
            consider(dim)
    for dim in layer.dimensions:
        consider(dim)

    max_dims = limit if limit is not None else int(getattr(settings, "why_max_dimensions", 12))
    return candidates[: max(1, max_dims)]


def _window_label(window: dict[str, Any] | None) -> str:
    if not window:
        return ""
    label = str(window.get("label") or "").strip()
    if label:
        return label
    start = str(window.get("start") or "")
    end = str(window.get("end") or "")
    if start and end:
        try:
            start_d = datetime.fromisoformat(start[:10]).date()
            end_d = datetime.fromisoformat(end[:10]).date()
            return format_window_label(start_d, end_d)
        except ValueError:
            return f"{start} to {end}"
    return start or end


def _filter_entries(
    base_constraints: list[dict[str, Any]],
    current_window: dict[str, Any],
    previous_window: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = [
        {
            "kind": "time_current",
            "label": f"Current: {_window_label(current_window)}",
            "start": current_window.get("start"),
            "end": current_window.get("end"),
        }
    ]
    if previous_window is not None:
        entries.append(
            {
                "kind": "time_comparison",
                "label": f"Comparison: {_window_label(previous_window)}",
                "start": previous_window.get("start"),
                "end": previous_window.get("end"),
            }
        )
    for c in base_constraints:
        if c.get("kind") in {"categorical", "entity"}:
            entries.append(
                {
                    "kind": str(c.get("kind")),
                    "column": str(c.get("column") or ""),
                    "value": c.get("value"),
                    "label": str(c.get("label") or f"{c.get('column')}={c.get('value')}"),
                }
            )
    return entries


_EXPLICIT_TIME_RE = re.compile(
    r"\b(?:19|20)\d{2}\b"
    r"|\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?|q[1-4]|today|yesterday|this\s+(?:week|month|quarter|year)|"
    r"last\s+(?:week|month|quarter|year)|ytd|mtd|qtd)\b",
    re.IGNORECASE,
)


def _parse_max_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if value is None:
        return None
    try:
        return datetime.fromisoformat(str(value)[:10]).date()
    except (TypeError, ValueError):
        return None


def _month_bounds(year: int, month: int) -> tuple[date, date]:
    start = date(year, month, 1)
    if month == 12:
        end = date(year + 1, 1, 1)
    else:
        end = date(year, month + 1, 1)
    return start, end


def _latest_complete_window(
    question: str,
    layer: SemanticLayer,
    *,
    db_path: str | None = None,
) -> dict[str, Any] | None:
    db_path = db_path or getattr(settings, "db_path", None)
    if not db_path:
        return None
    sql = f"SELECT MAX({layer.time_column}) AS max_time FROM {layer.time_table}"
    validated = validate_sql(
        sql,
        layer.table_names(),
        max_rows=1,
        table_columns=layer.table_columns(),
        pii_columns=layer.pii_columns(),
    )
    if not validated.ok:
        return None
    try:
        con = connect_readonly(db_path)
        try:
            rows = execute_readonly(
                con,
                validated.sql,
                max_rows=1,
                timeout_s=float(getattr(settings, "query_timeout_s", 10)),
            )
        finally:
            con.close()
    except Exception:  # noqa: BLE001 - fallback to clarification when metadata unavailable
        return None
    if not rows or not isinstance(rows[0], dict):
        return None
    max_date = _parse_max_date(rows[0].get("max_time"))
    if max_date is None:
        return None
    lowered = (question or "").casefold()
    if re.search(r"\b(?:monthly|month|month-to-date|mtd|this month|last month)\b", lowered):
        unit = "month"
    elif re.search(r"\b(?:quarterly|quarter|qtd|this quarter|last quarter)\b", lowered):
        unit = "quarter"
    else:
        unit = "year"
    if unit == "year":
        start, end = date(max_date.year, 1, 1), date(max_date.year + 1, 1, 1)
        if max_date + timedelta(days=1) < end:
            start, end = date(max_date.year - 1, 1, 1), date(max_date.year, 1, 1)
        label = str(start.year)
    elif unit == "month":
        start, end = _month_bounds(max_date.year, max_date.month)
        if max_date + timedelta(days=1) < end:
            prev_month = max_date.month - 1 or 12
            prev_year = max_date.year if max_date.month > 1 else max_date.year - 1
            start, end = _month_bounds(prev_year, prev_month)
        label = start.strftime("%B %Y")
    else:
        q = (max_date.month - 1) // 3 + 1
        q_start_month = (q - 1) * 3 + 1
        start = date(max_date.year, q_start_month, 1)
        if q == 4:
            end = date(max_date.year + 1, 1, 1)
        else:
            end = date(max_date.year, q_start_month + 3, 1)
        if max_date + timedelta(days=1) < end:
            prev_q = q - 1 or 4
            prev_year = max_date.year if q > 1 else max_date.year - 1
            q_start_month = (prev_q - 1) * 3 + 1
            start = date(prev_year, q_start_month, 1)
            if prev_q == 4:
                end = date(prev_year + 1, 1, 1)
            else:
                end = date(prev_year, q_start_month + 3, 1)
        label = f"Q{(start.month - 1) // 3 + 1} {start.year}"
    window: dict[str, Any] = {
        "kind": "time",
        "start": start.isoformat(),
        "end": end.isoformat(),
        "label": label,
        "table": layer.time_table,
        "column": layer.time_column,
    }
    previous = previous_comparable_window(window)
    return {
        "current_window": window,
        "previous_window": previous,
        "note": f"No period given; using {label}.",
    }


def _driver_candidates(layer: SemanticLayer) -> list[str]:
    configured = list(layer.dashboard.driver_dimensions)
    names = configured or _ordered_candidate_dimensions(layer)
    candidates: list[str] = []
    for name in names:
        dim = _dimension_by_name(layer, str(name))
        if dim is not None and _is_breakdown_dimension(layer, dim) and name not in candidates:
            candidates.append(dim.name)
    if not candidates:
        candidates = _ordered_candidate_dimensions(layer)
    return candidates


def parse_dashboard_request(
    question: str,
    layer: SemanticLayer,
    *,
    db_path: str | None = None,
) -> dict[str, Any] | None:
    """Deterministically parse a dashboard request before falling back to the LLM."""
    template = select_template(question)
    metrics = [
        metric.name
        for metric in layer.metrics
        if _metric_mentioned(question, metric)
    ]
    if not metrics and template == "overview":
        metrics = [
            name for name in layer.dashboard.headline_metrics
            if _metric_by_name(layer, name) is not None
        ]
    if not metrics:
        return None
    dims: list[str] = []
    for item in extract_breakdown_constraints(question, layer, {"metrics": metrics}):
        table = str(item.get("table") or "")
        column = str(item.get("column") or "")
        dim = next(
            (d for d in layer.dimensions if d.table == table and d.column == column),
            None,
        )
        if dim is not None and dim.name not in dims:
            dims.append(dim.name)
    constraints = extract_time_constraints(
        question,
        layer,
        {"metrics": metrics, "dimensions": dims},
        db_path=db_path or getattr(settings, "db_path", None),
    )
    time_range = None
    labels = [
        str(c.get("label") or "").strip()
        for c in constraints
        if str(c.get("label") or "").strip()
    ]
    if len(constraints) == 1 and labels:
        time_range = labels[0]
    return {
        "intent": "data",
        "metrics": metrics,
        "dimensions": dims,
        "filters": {},
        "time_range": time_range,
        "clarification": None,
    }


def _metric_mentioned(question: str, metric: Metric) -> bool:
    q_low = (question or "").casefold()
    terms = [metric.name.replace("_", " "), metric.label, *metric.synonyms]
    for term in terms:
        t = str(term or "").strip().casefold()
        if not t:
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", q_low):
            return True
    return False


def _choose_metrics(
    question: str,
    parsed: dict[str, Any],
    layer: SemanticLayer,
    template: DashboardTemplate,
) -> list[str]:
    valid_names = {m.name for m in layer.metrics}
    metrics: list[str] = []
    for raw in parsed.get("metrics") or []:
        name = str(raw)
        if name in valid_names and name not in metrics:
            metrics.append(name)
    if not metrics:
        for metric in layer.metrics:
            if _metric_mentioned(question, metric) and metric.name not in metrics:
                metrics.append(metric.name)
    if not metrics and template == "overview":
        for name in layer.dashboard.headline_metrics:
            if name in valid_names and name not in metrics:
                metrics.append(name)
    return metrics


def _choose_breakdown_dimension(
    question: str,
    parsed: dict[str, Any],
    layer: SemanticLayer,
    constraints: list[dict[str, Any]],
    *,
    excluded_cols: set[tuple[str, str]],
) -> str | None:
    # 1. Explicit breakdown constraint from resolver.
    for c in constraints:
        if c.get("kind") == "breakdown":
            table = str(c.get("table") or "")
            col = str(c.get("column") or "")
            dim = next(
                (
                    d
                    for d in layer.dimensions
                    if d.table == table and d.column == col and _is_breakdown_dimension(layer, d)
                ),
                None,
            )
            if dim is not None:
                return dim.name
    # 2. Explicit parsed dimension.
    for raw in parsed.get("dimensions") or []:
        dim = _dimension_by_name(layer, str(raw))
        if (
            dim is not None
            and _is_breakdown_dimension(layer, dim)
            and (dim.table.lower(), dim.column.lower()) not in excluded_cols
        ):
            return dim.name
    # 3. Default dimensions from semantic YAML.
    candidates = _ordered_candidate_dimensions(layer, excluded=excluded_cols)
    if candidates:
        return candidates[0]
    fallback = _ordered_candidate_dimensions(layer, excluded=set())
    return fallback[0] if fallback else None


def _title_for_dashboard(
    template: DashboardTemplate,
    layer: SemanticLayer,
    primary_metric: str,
    base_constraints: list[dict[str, Any]],
    current_window: dict[str, Any],
    previous_window: dict[str, Any] | None,
) -> str:
    label = _metric_label(layer, primary_metric)
    scope_parts = [
        str(c.get("value"))
        for c in base_constraints
        if c.get("kind") in {"categorical", "entity"} and c.get("value") is not None
    ]
    cur_label = _window_label(current_window)
    prev_label = _window_label(previous_window)
    if template == "compare" and prev_label:
        time_part = f"{prev_label} vs {cur_label}"
    else:
        time_part = cur_label
    parts = [label]
    if scope_parts:
        parts.append(", ".join(scope_parts))
    if time_part:
        parts.append(time_part)
    prefix = {
        "overview": "Overview",
        "diagnose": "Diagnosis",
        "compare": "Comparison",
    }[template]
    return f"{prefix}: {' — '.join(parts)}"


def _clarification_result(kind: Literal["metric", "time_range"], layer: SemanticLayer) -> dict[str, Any]:
    if kind == "metric":
        options = [m.name for m in layer.metrics]
        question = "Which metric would you like on the dashboard?"
    else:
        options = ["2024", "2025", "January 2024", "all time"]
        question = "Which time period should the dashboard cover?"
    return {
        "needs_clarification": True,
        "clarification": question,
        "clarification_payload": {
            "question": question,
            "options": options,
            "kind": kind,
        },
        "clarification_context": {"kind": kind},
        "panels": [],
    }


def _direction_preference(question: str) -> str | None:
    down = bool(_DOWN_WORD_RE.search(question or ""))
    up = bool(_UP_WORD_RE.search(question or ""))
    if down and not up:
        return "down"
    if up and not down:
        return "up"
    return None


def build_dashboard_plan(
    question: str,
    layer: SemanticLayer,
    parsed: dict[str, Any] | None = None,
    constraints: list[dict[str, Any]] | None = None,
    *,
    allow_clarification: bool = True,
    question_started_at: float | None = None,
    db_path: str | None = None,
) -> dict[str, Any]:
    """Build a deterministic, code-only dashboard plan (bounded panels)."""
    parsed = dict(parsed or {})
    constraints = list(constraints or [])
    template = select_template(question)
    notes: list[str] = []

    metrics = _choose_metrics(question, parsed, layer, template)
    if not metrics:
        if allow_clarification:
            return _clarification_result("metric", layer)
        if layer.dashboard.headline_metrics:
            metrics = list(layer.dashboard.headline_metrics[:2])
        elif layer.metrics:
            metrics = [layer.metrics[0].name]
        else:
            return _clarification_result("metric", layer)

    primary_metric = metrics[0]
    time_constraints = [c for c in constraints if c.get("kind") == "time"]
    if not time_constraints and parsed.get("time_range"):
        time_constraints = extract_time_constraints(
            str(parsed["time_range"]),
            layer,
            parsed,
            db_path=db_path or getattr(settings, "db_path", None),
        )

    current_window: dict[str, Any] | None = None
    previous_window: dict[str, Any] | None = None
    if template == "compare":
        pair = _extract_compare_windows(question, layer, parsed, time_constraints)
        if pair is not None:
            current_window, previous_window = pair
    elif time_constraints:
        if len(time_constraints) >= 2:
            ordered = sorted(time_constraints[:2], key=lambda c: str(c.get("start") or ""))
            current_window = dict(ordered[1])
            previous_window = dict(ordered[0])
        else:
            current_window = dict(time_constraints[0])
            previous_window = previous_comparable_window(current_window)

    if current_window is None:
        has_explicit_time = bool(_EXPLICIT_TIME_RE.search(question or "")) or bool(
            parsed.get("time_range")
        )
        if not has_explicit_time:
            fallback = _latest_complete_window(question, layer, db_path=db_path)
            if fallback is not None:
                current_window = fallback["current_window"]
                previous_window = fallback["previous_window"]
                notes.append(str(fallback["note"]))
    if current_window is None:
        return _clarification_result("time_range", layer)

    base_constraints = [
        dict(c)
        for c in constraints
        if c.get("kind") in {"categorical", "entity"}
    ]
    filtered_cols = {
        (str(c.get("table") or "").lower(), str(c.get("column") or "").lower())
        for c in base_constraints
        if c.get("kind") in {"categorical", "entity"}
    }
    primary_dim = _choose_breakdown_dimension(
        question, parsed, layer, constraints, excluded_cols=filtered_cols
    )
    driver_candidates = _driver_candidates(layer)

    metric_label = _metric_label(layer, primary_metric)
    cur_label = _window_label(current_window)
    prev_label = _window_label(previous_window)
    trend_window = _combined_window(current_window, previous_window)
    grain = _trend_grain(current_window)
    kpi_metrics = metrics[:2]
    if template == "overview" and len(kpi_metrics) == 1:
        for h in layer.dashboard.headline_metrics:
            if h != primary_metric and _metric_by_name(layer, h) is not None:
                kpi_metrics.append(h)
                if len(kpi_metrics) >= 2:
                    break

    panels: list[PlanPanel] = []
    if template == "overview":
        panels.append(
            PlanPanel(
                id=1,
                type="kpi_row",
                title=f"Headline KPIs ({cur_label})",
                mode="kpi",
                metrics=kpi_metrics,
                window=current_window,
                previous_window=previous_window,
                base_constraints=base_constraints,
                question=question,
            )
        )
        panels.append(
            PlanPanel(
                id=2,
                type="line",
                title=f"{metric_label} trend by {grain} ({_window_label(trend_window)})",
                mode="trend",
                metrics=[primary_metric],
                grain=grain,
                window=current_window,
                previous_window=previous_window,
                base_constraints=base_constraints,
                question=question,
            )
        )
        if primary_dim:
            dim_label = primary_dim.replace("_", " ").title()
            panels.append(
                PlanPanel(
                    id=3,
                    type="bar",
                    title=f"{metric_label} by {dim_label} ({cur_label})",
                    mode="breakdown",
                    metrics=[primary_metric],
                    by=primary_dim,
                    window=current_window,
                    previous_window=previous_window,
                    base_constraints=base_constraints,
                    question=question,
                )
            )
            panels.append(
                PlanPanel(
                    id=4,
                    type="table",
                    title=f"Top {dim_label} segments by {metric_label}",
                    mode="table",
                    metrics=[primary_metric],
                    by=primary_dim,
                    limit=10,
                    window=current_window,
                    previous_window=previous_window,
                    base_constraints=base_constraints,
                    question=question,
                )
            )
    elif template == "diagnose":
        panels.append(
            PlanPanel(
                id=1,
                type="kpi_row",
                title=f"{metric_label}: Current ({cur_label}) vs Comparison ({prev_label})",
                mode="kpi",
                metrics=[primary_metric],
                window=current_window,
                previous_window=previous_window,
                base_constraints=base_constraints,
                question=question,
            )
        )
        panels.append(
            PlanPanel(
                id=2,
                type="line",
                title=f"{metric_label} trend by {grain} ({_window_label(trend_window)})",
                mode="trend",
                metrics=[primary_metric],
                grain=grain,
                window=current_window,
                previous_window=previous_window,
                base_constraints=base_constraints,
                question=question,
            )
        )
        waterfall_count = min(
            max(0, int(getattr(settings, "dashboard_max_waterfalls", 2))),
            MAX_PANELS,
        )
        for rank_index in range(waterfall_count):
            panels.append(
                PlanPanel(
                    id=len(panels) + 1,
                    type="waterfall",
                    title=f"Driver waterfall {rank_index + 1} of {metric_label} change",
                    mode="waterfall",
                    metrics=[primary_metric],
                    by=driver_candidates[0] if driver_candidates else primary_dim,
                    window=current_window,
                    previous_window=previous_window,
                    base_constraints=base_constraints,
                    candidate_dimensions=driver_candidates,
                    rank_index=rank_index,
                    question=question,
                )
            )
        table_dim = driver_candidates[0] if driver_candidates else primary_dim
        if table_dim:
            panels.append(
                PlanPanel(
                    id=len(panels) + 1,
                    type="delta_table",
                    title=f"{metric_label} change by segment ({cur_label})",
                    mode="delta_table",
                    metrics=[primary_metric],
                    by=table_dim,
                    limit=20,
                    window=current_window,
                    previous_window=previous_window,
                    base_constraints=base_constraints,
                    candidate_dimensions=driver_candidates or [table_dim],
                    question=question,
                )
            )
        decomp_hints = list(layer.dashboard.decompositions.get(primary_metric) or [])
        volume_hints = [d for d in decomp_hints if d.kind == "volume_basket"]
        fx_hints = [d for d in decomp_hints if d.kind == "fx"]
        for decomp in volume_hints:
            if previous_window is None:
                continue
            decomp_dim = decomp.dimension or primary_dim or table_dim
            if not decomp_dim:
                continue
            panels.append(
                PlanPanel(
                    id=len(panels) + 1,
                    type="table",
                    title=f"Volume vs basket effect on {metric_label}",
                    mode="volume_basket",
                    metrics=[primary_metric],
                    by=decomp_dim,
                    window=current_window,
                    previous_window=previous_window,
                    base_constraints=base_constraints,
                    decomposition=decomp.model_dump(),
                    question=question,
                )
            )
        for decomp in fx_hints:
            if previous_window is None:
                continue
            decomp_dim = decomp.dimension or (
                "currency"
                if _dimension_by_name(layer, "currency") is not None
                else (primary_dim or table_dim)
            )
            if decomp_dim:
                panels.append(
                    PlanPanel(
                        id=len(panels) + 1,
                        type="waterfall",
                        title=f"{metric_label} FX vs local-currency effect by {decomp_dim}",
                        mode="fx_waterfall",
                        metrics=[primary_metric],
                        by=decomp_dim,
                        window=current_window,
                        previous_window=previous_window,
                        base_constraints=base_constraints,
                        decomposition=decomp.model_dump(),
                        question=question,
                    )
                )
    else:  # compare
        panels.append(
            PlanPanel(
                id=1,
                type="kpi_row",
                title=f"{metric_label}: Current ({cur_label}) vs Comparison ({prev_label})",
                mode="compare_kpi",
                metrics=[primary_metric],
                window=current_window,
                previous_window=previous_window,
                base_constraints=base_constraints,
                question=question,
            )
        )
        if primary_dim:
            dim_label = primary_dim.replace("_", " ").title()
            panels.append(
                PlanPanel(
                    id=2,
                    type="bar",
                    title=f"{metric_label} by {dim_label}: Current ({cur_label}) vs Comparison ({prev_label})",
                    mode="compare_bar",
                    metrics=[primary_metric],
                    by=primary_dim,
                    window=current_window,
                    previous_window=previous_window,
                    base_constraints=base_constraints,
                    question=question,
                )
            )
            panels.append(
                PlanPanel(
                    id=3,
                    type="table",
                    title=f"{metric_label} delta by {dim_label}",
                    mode="compare_table",
                    metrics=[primary_metric],
                    by=primary_dim,
                    limit=15,
                    window=current_window,
                    previous_window=previous_window,
                    base_constraints=base_constraints,
                    question=question,
                )
            )

    panels = panels[:MAX_PANELS]
    started = question_started_at or time.monotonic()
    remaining = max(1.0, float(settings.question_budget_s) - (time.monotonic() - started))
    panel_timeout_s = min(
        float(settings.dashboard_panel_timeout_s),
        max(1.0, remaining / max(1, len(panels))),
    )
    plan_id = uuid.uuid4().hex
    return {
        "needs_clarification": False,
        "plan_id": plan_id,
        "template": template,
        "title": _title_for_dashboard(
            template, layer, primary_metric, base_constraints, current_window, previous_window
        ),
        "question": question,
        "primary_metric": primary_metric,
        "metrics": metrics,
        "direction_preference": _direction_preference(question),
        "filters": _filter_entries(base_constraints, current_window, previous_window),
        "current_window": current_window,
        "previous_window": previous_window,
        "notes": notes,
        "panel_timeout_s": round(panel_timeout_s, 3),
        "panels": [p.model_dump() for p in panels],
    }

plan_dashboard = build_dashboard_plan
