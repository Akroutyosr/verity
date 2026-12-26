"""Historical change variability for premise checks, using the anomaly detector."""
from __future__ import annotations

import logging
import math
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd

from verity.analytics.anomalies import latest_rolling_zscore
from verity.db.connection import connect_readonly, execute_readonly
from verity.semantic.schema import SemanticLayer
from verity.sql.builder import build_sql
from verity.sql.validator import validate_sql

logger = logging.getLogger(__name__)


def _parse_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return datetime.fromisoformat(str(value)[:10]).date()
    except (TypeError, ValueError):
        return None


def historical_change_variability(
    layer: SemanticLayer,
    metric_name: str,
    base_constraints: list[dict[str, Any]],
    current_window: dict[str, Any] | None,
    *,
    db_path: str,
    timeout_s: float = 10.0,
    history_blocks: int = 10,
    threshold: float = 2.0,
    max_rows: int = 1000,
) -> dict[str, Any] | None:
    """Measure how unusual the current-window change is versus prior comparable windows."""
    if not current_window:
        return None
    start = _parse_date(current_window.get("start"))
    end = _parse_date(current_window.get("end"))
    if start is None or end is None:
        return None
    period_days = (end - start).days
    if period_days <= 0:
        return None
    metric = layer.metric(metric_name)
    if metric is None:
        return None
    max_blocks_by_rows = max(2, int(max_rows) // max(1, period_days))
    blocks = min(max(2, int(history_blocks)), max_blocks_by_rows)
    history_start = start - timedelta(days=period_days * (blocks - 1))
    time_table = str(current_window.get("table") or layer.time_table)
    time_column = str(current_window.get("column") or layer.time_column)
    constraints = [
        dict(c)
        for c in base_constraints
        if c.get("kind") in {"categorical", "entity", "metric_filter"}
    ]
    constraints.extend(
        [
            {
                "kind": "time_breakdown",
                "table": time_table,
                "column": time_column,
                "grain": "day",
                "label": "time_grain=day",
            },
            {
                "kind": "time",
                "table": time_table,
                "column": time_column,
                "start": history_start.isoformat(),
                "end": end.isoformat(),
                "label": "premise history",
            },
        ]
    )
    sql = build_sql(
        layer,
        {"metrics": [metric_name], "dimensions": []},
        constraints,
        question="",
    )
    if not sql:
        return None
    validated = validate_sql(
        sql,
        layer.table_names(),
        max_rows,
        table_columns=layer.table_columns(),
        pii_columns=layer.pii_columns(),
    )
    if not validated.ok:
        logger.debug("premise history SQL rejected: %s", "; ".join(validated.errors))
        return None
    try:
        con = connect_readonly(db_path)
        try:
            rows = execute_readonly(
                con,
                validated.sql,
                max_rows=max(1, int(max_rows)),
                timeout_s=max(0.1, float(timeout_s)),
            )
        finally:
            con.close()
    except Exception as exc:  # noqa: BLE001 - variability is auxiliary
        logger.debug("premise history query failed: %s", exc)
        return None
    if not rows:
        return None
    frame = pd.DataFrame(rows)
    if "day" not in frame.columns or metric_name not in frame.columns:
        return None
    parsed_days = [_parse_date(value) for value in frame["day"]]
    values_by_day: dict[date, float] = {}
    for day, raw_value in zip(parsed_days, frame[metric_name]):
        if day is None:
            continue
        try:
            number = float(raw_value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(number):
            continue
        values_by_day[day] = values_by_day.get(day, 0.0) + number
    if not values_by_day:
        return None
    first_day = min(values_by_day)
    last_day = end - timedelta(days=1)
    if first_day > last_day:
        return None
    daily_index = pd.date_range(first_day.isoformat(), last_day.isoformat(), freq="D")
    daily_values = [values_by_day.get(index.date(), 0.0) for index in daily_index]
    block_values: list[float] = []
    block_end = end
    for _ in range(blocks):
        block_start = block_end - timedelta(days=period_days)
        if block_start < first_day:
            break
        chunk = [
            value
            for index, value in zip(daily_index, daily_values)
            if block_start <= index.date() < block_end
        ]
        if len(chunk) != period_days:
            break
        if metric.additive:
            block_values.append(math.fsum(chunk))
        else:
            block_values.append(math.fsum(chunk) / len(chunk))
        block_end = block_start
    block_values.reverse()
    if len(block_values) < 5:
        return {
            "method": "rolling_zscore",
            "z_score": None,
            "threshold": float(threshold),
            "is_unusual": None,
            "blocks": len(block_values),
            "period_days": period_days,
            "window": 0,
        }
    changes = [
        block_values[index] - block_values[index - 1]
        for index in range(1, len(block_values))
    ]
    detector_window = min(7, max(2, len(changes) - 1))
    score = latest_rolling_zscore(changes, window=detector_window)
    return {
        "method": "rolling_zscore",
        "z_score": score,
        "threshold": float(threshold),
        "is_unusual": None if score is None else abs(score) >= float(threshold),
        "blocks": len(block_values),
        "period_days": period_days,
        "window": detector_window,
    }
