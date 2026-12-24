"""Deterministic chart selection. The model never chooses fields from data."""
from __future__ import annotations

import math
import re
from datetime import date, datetime
from typing import Any

import pandas as pd

_TIME_NAME_RE = re.compile(
    r"^(?:month|week|year|quarter|day|hour|date|time|period|week_start|month_start)$",
    re.IGNORECASE,
)
_TIME_VALUE_RE = re.compile(
    r"^\d{4}(?:-(?:Q[1-4]|\d{2})(?:-\d{2})?)?(?:[T ].*)?$", re.IGNORECASE
)


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return None
        return value
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            return str(value)
    return str(value)


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            return None
        return float(value)
    text = str(value).strip().replace(",", "")
    is_percent = text.endswith("%")
    if is_percent:
        text = text[:-1].strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return number / 100.0 if is_percent else number


def _is_time_column(name: str, values: list[Any]) -> bool:
    if _TIME_NAME_RE.match(str(name).strip()):
        return True
    non_empty = [value for value in values if value not in (None, "")]
    if not non_empty:
        return False
    if not all(isinstance(value, (datetime, date, pd.Timestamp)) for value in non_empty) and not all(
        _TIME_VALUE_RE.match(str(value).strip()) for value in non_empty
    ):
        return False
    try:
        parsed = pd.to_datetime(pd.Series(non_empty), errors="coerce")
    except (TypeError, ValueError):
        return False
    return bool(parsed.notna().all())


def _normalize(
    data: Any, rows: list[dict[str, Any]] | None
) -> tuple[list[str], list[dict[str, Any]]]:
    if isinstance(data, pd.DataFrame):
        frame = data.copy()
        frame = frame.where(pd.notna(frame), None)
        return [str(col) for col in frame.columns], frame.to_dict(orient="records")
    if rows is not None:
        columns = [str(col) for col in (data or [])]
        records = [dict(row) for row in rows]
        return columns, records
    if isinstance(data, list) and data and isinstance(data[0], dict):
        return [str(key) for key in data[0]], [dict(row) for row in data]
    return [str(col) for col in (data or [])], []


def choose_chart(
    data: Any,
    rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Choose a deterministic Vega-Lite-like chart spec from columns/rows.

    Accepts a pandas DataFrame or ``columns, rows``. Rules: one numeric column
    -> histogram; time + numeric -> line; numeric + numeric -> scatter;
    category + numeric -> bar. Ambiguous or wide tables return None.
    """
    columns, records = _normalize(data, rows)
    if not columns:
        return None
    if records and any(column not in records[0] for column in columns):
        return None
    records = [{column: row.get(column) for column in columns} for row in records]
    if len(columns) == 1:
        column = columns[0]
        values = [row.get(column) for row in records]
        numeric_values = [_numeric(value) for value in values if value not in (None, "")]
        if not numeric_values or any(value is None for value in numeric_values):
            return None
        cleaned = [
            {column: _numeric(row.get(column))}
            for row in records
            if row.get(column) not in (None, "")
        ]
        return {
            "kind": "histogram",
            "type": "histogram",
            "mark": "bar",
            "x": column,
            "y": None,
            "encoding": {
                "x": {"field": column, "type": "quantitative", "bin": True},
                "y": {"aggregate": "count", "type": "quantitative"},
            },
            "data": cleaned,
        }
    if len(columns) != 2 or not records:
        return None

    first, second = columns
    first_values = [row.get(first) for row in records]
    second_values = [row.get(second) for row in records]
    first_numeric = bool(first_values) and all(
        _numeric(value) is not None for value in first_values if value not in (None, "")
    ) and any(value not in (None, "") for value in first_values)
    second_numeric = bool(second_values) and all(
        _numeric(value) is not None for value in second_values if value not in (None, "")
    ) and any(value not in (None, "") for value in second_values)
    first_time = _is_time_column(first, first_values)
    second_time = _is_time_column(second, second_values)

    kind: str
    mark: str
    x_field, y_field = first, second
    x_type, y_type = "nominal", "quantitative"
    if first_numeric and second_numeric:
        kind, mark = "scatter", "point"
        x_type = y_type = "quantitative"
    elif first_time and second_numeric:
        kind, mark = "line", "line"
        x_type = "temporal"
    elif second_time and first_numeric:
        kind, mark = "line", "line"
        x_field, y_field = second, first
        x_type, y_type = "temporal", "quantitative"
    elif first_numeric and not second_numeric:
        kind, mark = "bar", "bar"
        x_field, y_field = second, first
        x_type, y_type = "nominal", "quantitative"
    elif second_numeric and not first_numeric:
        kind, mark = "bar", "bar"
        x_type, y_type = "nominal", "quantitative"
    else:
        return None

    if kind in {"line", "bar"} and y_field is None:
        return None
    cleaned_records: list[dict[str, Any]] = []
    for row in records:
        x_raw = row.get(x_field)
        y_raw = row.get(y_field)
        if x_raw in (None, "") or y_raw in (None, ""):
            continue
        if kind == "line":
            parsed = pd.to_datetime(pd.Series([x_raw]), errors="coerce").iloc[0]
            x_value = parsed.isoformat() if not pd.isna(parsed) else _json_safe(x_raw)
        else:
            x_value = _json_safe(x_raw)
        y_value = _numeric(y_raw) if y_type == "quantitative" else _json_safe(y_raw)
        if y_type == "quantitative" and y_value is None:
            continue
        cleaned_records.append({x_field: x_value, y_field: y_value})
    if not cleaned_records:
        return None
    return {
        "kind": kind,
        "type": kind,
        "mark": mark,
        "x": x_field,
        "y": y_field,
        "encoding": {
            "x": {"field": x_field, "type": x_type},
            "y": {"field": y_field, "type": y_type},
        },
        "data": cleaned_records,
    }


chart_spec = choose_chart
