"""Deterministic panel execution for dashboard mode. Pure code + DuckDB (no LLM)."""
from __future__ import annotations

import logging
import math
import re
from collections import deque
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import pandas as pd

from verity.analytics.anomalies import detect_anomalies
from verity.analytics.drivers import driver_analysis, fx_decomposition
from verity.analytics.period import compare_periods
from verity.config import settings
from verity.dashboard.variability import historical_change_variability
from verity.db.connection import connect_readonly, execute_readonly
from verity.semantic.schema import Dimension, Join, SemanticLayer
from verity.sql.builder import build_sql
from verity.sql.validator import (
    check_conformance,
    clean_error_text,
    dry_run,
    validate_sql,
)

logger = logging.getLogger(__name__)

_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, Decimal):
        f = float(value)
        return None if not math.isfinite(f) else f
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except (ValueError, AttributeError):
            return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def _format_value(value: Any, column: str = "") -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (datetime, date, pd.Timestamp)):
        if isinstance(value, str):
            return value
        return value.strftime("%Y-%m-%d")
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, (float, Decimal)):
        num = float(value)
        if not math.isfinite(num):
            return str(num)
        if "pct" in column.lower():
            return f"{num:+.1f}%"
        if num.is_integer() and abs(num) >= 1:
            return f"{round(num):,}"
        return f"{num:,.2f}"
    return str(value)


def _display_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {str(k): _format_value(v, str(k)) for k, v in row.items()}
        for row in rows
    ]


def _dimension(layer: SemanticLayer, name: str | None) -> Dimension | None:
    if not name:
        return None
    return next((d for d in layer.dimensions if d.name == name), None)


def _metric_unit(layer: SemanticLayer, metric_name: str | None) -> str:
    if not metric_name:
        return ""
    metric = layer.metric(metric_name)
    return metric.unit if metric is not None else ""


def _metric_label(layer: SemanticLayer, metric_name: str) -> str:
    metric = layer.metric(metric_name)
    if metric is not None and metric.label:
        return metric.label
    return metric_name.replace("_", " ").title()


def _direction(value: Any) -> str:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "flat"
    if not math.isfinite(num) or num == 0:
        return "flat"
    return "up" if num > 0 else "down"


def _normalize_fact(
    fact_id: str,
    label: str,
    value: Any,
    unit: str,
    panel_id: int,
    tool: str,
    **evidence: Any,
) -> dict[str, Any]:
    return {
        "id": fact_id,
        "label": label,
        "value": _json_safe(value),
        "unit": unit,
        "direction": _direction(value),
        "evidence": _json_safe({"tool": tool, "panel_id": panel_id, **evidence}),
    }


def _window_constraints(
    base_constraints: list[dict[str, Any]],
    window: dict[str, Any] | None,
    *,
    dimension: Dimension | None = None,
    grain: str | None = None,
    layer_time_table: str = "",
    layer_time_column: str = "",
) -> list[dict[str, Any]]:
    constraints = [
        dict(c)
        for c in base_constraints
        if c.get("kind") in {"categorical", "entity", "metric_filter"}
    ]
    if dimension is not None:
        constraints.append(
            {
                "kind": "breakdown",
                "table": dimension.table,
                "column": dimension.column,
                "label": f"group_by={dimension.table}.{dimension.column}",
            }
        )
    if grain:
        constraints.append(
            {
                "kind": "time_breakdown",
                "table": layer_time_table,
                "column": layer_time_column,
                "grain": grain,
                "label": f"time_grain={grain}",
            }
        )
    if window is not None:
        constraints.append(dict(window))
    return constraints


def _validate_and_run(
    sql: str,
    layer: SemanticLayer,
    constraints: list[dict[str, Any]],
    *,
    db_path: str,
    timeout_s: float,
    needed_tables: set[str] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Validate SQL, run conformance + dry_run, then execute read-only."""
    table_cols = layer.table_columns()
    pii_cols = layer.pii_columns()
    validated = validate_sql(
        sql,
        layer.table_names(),
        settings.max_rows,
        table_columns=table_cols,
        pii_columns=pii_cols,
    )
    if not validated.ok:
        raise ValueError("; ".join(validated.errors))

    conf_errors = check_conformance(
        sql,
        constraints,
        {},
        table_cols,
        needed_tables=needed_tables,
    )
    if conf_errors:
        raise ValueError("; ".join(conf_errors))

    dry_errors = dry_run(validated.sql, db_path=db_path, timeout_s=timeout_s)
    if dry_errors:
        raise ValueError("; ".join(dry_errors))

    con = connect_readonly(db_path)
    try:
        rows = execute_readonly(
            con,
            validated.sql,
            max_rows=settings.max_rows,
            timeout_s=timeout_s,
        )
    finally:
        con.close()
    return _json_safe(rows), validated.sql


def _join_graph(layer: SemanticLayer) -> dict[str, list[tuple[str, Join]]]:
    graph: dict[str, list[tuple[str, Join]]] = {t.name: [] for t in layer.tables}
    for join in layer.joins:
        lt = join.left.split(".", 1)[0]
        rt = join.right.split(".", 1)[0]
        if lt in graph and rt in graph:
            graph[lt].append((rt, join))
            graph[rt].append((lt, join))
    return graph


def _join_path(
    graph: dict[str, list[tuple[str, Join]]], start: str, goal: str
) -> list[tuple[str, str, Join]] | None:
    if start == goal:
        return []
    queue: deque[str] = deque([start])
    parent: dict[str, tuple[str, Join] | None] = {start: None}
    while queue:
        cur = queue.popleft()
        for nxt, join in graph.get(cur, []):
            if nxt in parent:
                continue
            parent[nxt] = (cur, join)
            if nxt == goal:
                path: list[tuple[str, str, Join]] = []
                node = goal
                while parent[node] is not None:
                    prev, edge = parent[node]
                    path.append((prev, node, edge))
                    node = prev
                path.reverse()
                return path
            queue.append(nxt)
    return None


def _build_fx_sql(
    layer: SemanticLayer,
    dimension: Dimension,
    local_col: str,
    fx_col: str,
    constraints: list[dict[str, Any]],
) -> tuple[str | None, set[str]]:
    if not (
        _SAFE_IDENT_RE.match(local_col)
        and _SAFE_IDENT_RE.match(fx_col)
        and _SAFE_IDENT_RE.match(dimension.column)
    ):
        return None, set()
    base = layer.time_table
    needed = {base, dimension.table}
    for c in constraints:
        t = str(c.get("table") or "")
        if t:
            needed.add(t)
    graph = _join_graph(layer)
    joined = {base}
    join_clauses: list[str] = []
    for target in sorted(needed - {base}):
        path = _join_path(graph, base, target)
        if path is None:
            return None, set()
        for frm, to, join in path:
            if to in joined:
                continue
            if frm not in joined:
                return None, set()
            join_clauses.append(f"JOIN {to} ON {join.left} = {join.right}")
            joined.add(to)

    predicates: list[str] = []
    for c in constraints:
        kind = c.get("kind")
        if kind == "time":
            t = str(c.get("table") or base)
            col = str(c.get("column") or layer.time_column)
            s = str(c.get("start") or "").replace("'", "''")
            e = str(c.get("end") or "").replace("'", "''")
            predicates.append(f"{t}.{col} >= '{s}' AND {t}.{col} < '{e}'")
        elif kind in {"categorical", "entity"}:
            t = str(c.get("table") or "")
            col = str(c.get("column") or "")
            val = str(c.get("value") or "").replace("'", "''")
            if t and col:
                predicates.append(f"{t}.{col} = '{val}'")

    sql = (
        f"SELECT {dimension.table}.{dimension.column} AS {dimension.column}, "
        f"SUM({base}.{local_col}) AS {local_col}, "
        f"CASE WHEN SUM({base}.{local_col}) = 0 THEN 0.0 "
        f"ELSE SUM({base}.{local_col} * {base}.{fx_col}) / SUM({base}.{local_col}) END AS {fx_col} "
        f"FROM {base}"
    )
    if join_clauses:
        sql += " " + " ".join(join_clauses)
    if predicates:
        sql += " WHERE " + " AND ".join(predicates)
    sql += " GROUP BY 1 ORDER BY 2 DESC, 1 ASC"
    return sql, joined


def _failed_panel(
    panel: dict[str, Any],
    error: str,
    *,
    sql: str = "",
) -> dict[str, Any]:
    return {
        "id": int(panel["id"]),
        "type": panel["type"],
        "title": str(panel.get("title") or ""),
        "takeaway": f"Panel failed: {clean_error_text(error)}",
        "metrics": list(panel.get("metrics") or []),
        "by": panel.get("by"),
        "columns": [],
        "rows": [],
        "display_rows": [],
        "sql": sql,
        "executed_sql": "",
        "status": "failed",
        "error": clean_error_text(error),
        "plan_id": panel.get("plan_id"),
        "mode": panel.get("mode"),
        "sql_path": "builder",
        "facts": [],
        "notes": [],
        "full_breakdown": False,
    }


def _execute_kpi(
    panel: dict[str, Any],
    layer: SemanticLayer,
    db_path: str,
    timeout_s: float,
) -> dict[str, Any]:
    metrics = list(panel.get("metrics") or [])
    base_constraints = list(panel.get("base_constraints") or [])
    current_window = panel.get("window")
    previous_window = panel.get("previous_window")
    cur_constraints = _window_constraints(base_constraints, current_window)
    cur_sql = build_sql(
        layer,
        {"metrics": metrics, "dimensions": []},
        cur_constraints,
        question="",
    )
    if not cur_sql:
        return _failed_panel(panel, "could not build SQL for KPI panel")
    cur_rows, cur_exec = _validate_and_run(
        cur_sql, layer, cur_constraints, db_path=db_path, timeout_s=timeout_s
    )
    cur_row = cur_rows[0] if cur_rows else {}

    prev_row: dict[str, Any] = {}
    has_comparison = False
    if previous_window is not None:
        prev_constraints = _window_constraints(base_constraints, previous_window)
        prev_sql = build_sql(
            layer,
            {"metrics": metrics, "dimensions": []},
            prev_constraints,
            question="",
        )
        if prev_sql:
            try:
                prev_rows, _ = _validate_and_run(
                    prev_sql, layer, prev_constraints, db_path=db_path, timeout_s=timeout_s
                )
                if prev_rows:
                    prev_row = prev_rows[0]
                    has_comparison = True
            except Exception as exc:  # noqa: BLE001 - comparison period optional
                logger.debug("KPI previous window query failed: %s", exc)

    rows: list[dict[str, Any]] = []
    facts: list[dict[str, Any]] = []
    takeaway_parts: list[str] = []
    for metric_name in metrics:
        cur_raw = cur_row.get(metric_name)
        cur_val = float(cur_raw) if cur_raw is not None else 0.0
        prev_raw = prev_row.get(metric_name) if has_comparison else None
        prev_val = float(prev_raw) if prev_raw is not None else None
        label = _metric_label(layer, metric_name)
        unit = _metric_unit(layer, metric_name)
        if prev_val is not None:
            comp = compare_periods(cur_val, prev_val)
            abs_change: float | None = comp.abs_change
            pct_change = comp.pct_change
            pct_text = f"{pct_change:+.1f}%" if pct_change is not None else "n/a (prior is 0)"
            variation = None
            if current_window is not None:
                try:
                    variation = historical_change_variability(
                        layer,
                        metric_name,
                        base_constraints,
                        current_window,
                        db_path=db_path,
                        timeout_s=timeout_s,
                        history_blocks=settings.premise_history_blocks,
                        threshold=settings.premise_z_threshold,
                        max_rows=settings.max_rows,
                    )
                except Exception as exc:  # noqa: BLE001 - variation is auxiliary
                    logger.debug("KPI variability lookup failed: %s", exc)
            takeaway_parts.append(
                f"{label}: {cur_val:,.2f} vs {prev_val:,.2f} ({pct_text})"
            )
            evidence: dict[str, Any] = {
                "metric": metric_name,
                "current": cur_val,
                "previous": prev_val,
                "abs_change": abs_change,
                "pct_change": pct_change,
            }
            if variation is not None:
                evidence["variation"] = variation
            facts.append(
                _normalize_fact(
                    f"kpi_{metric_name}",
                    (
                        f"{label} moved from {prev_val:,.2f} to {cur_val:,.2f} "
                        f"({abs_change:+,.2f}; {pct_text})"
                    ),
                    abs_change,
                    unit,
                    int(panel["id"]),
                    "compare_periods",
                    **evidence,
                )
            )
        else:
            abs_change = None
            pct_change = None
            takeaway_parts.append(f"{label}: {cur_val:,.2f}")
            facts.append(
                _normalize_fact(
                    f"kpi_{metric_name}",
                    f"{label} is {cur_val:,.2f}",
                    cur_val,
                    unit,
                    int(panel["id"]),
                    "kpi",
                    metric=metric_name,
                    current=cur_val,
                )
            )
        rows.append(
            _json_safe(
                {
                    "metric": metric_name,
                    "label": label,
                    "current": cur_val,
                    "previous": prev_val,
                    "abs_change": abs_change,
                    "pct_change": pct_change,
                    "unit": unit,
                }
            )
        )

    columns = ["metric", "label", "current", "previous", "abs_change", "pct_change", "unit"]
    return {
        "id": int(panel["id"]),
        "type": panel["type"],
        "title": str(panel.get("title") or ""),
        "takeaway": "; ".join(takeaway_parts) + ("." if takeaway_parts else ""),
        "metrics": metrics,
        "by": None,
        "columns": columns,
        "rows": rows,
        "display_rows": _display_rows(rows),
        "sql": cur_sql,
        "executed_sql": cur_exec,
        "status": "ok",
        "error": None,
        "plan_id": panel.get("plan_id"),
        "mode": panel.get("mode"),
        "sql_path": "builder",
        "facts": facts,
        "notes": [] if has_comparison else ["No comparison period available."],
        "has_comparison": has_comparison,
        "full_breakdown": False,
    }


def _execute_trend(
    panel: dict[str, Any],
    layer: SemanticLayer,
    db_path: str,
    timeout_s: float,
) -> dict[str, Any]:
    metrics = list(panel.get("metrics") or [])
    metric_name = metrics[0]
    grain = str(panel.get("grain") or "month")
    constraints = _window_constraints(
        list(panel.get("base_constraints") or []),
        panel.get("window"),
        grain=grain,
        layer_time_table=layer.time_table,
        layer_time_column=layer.time_column,
    )
    sql = build_sql(
        layer,
        {"metrics": [metric_name], "dimensions": []},
        constraints,
        question="",
    )
    if not sql:
        return _failed_panel(panel, "could not build SQL for trend panel")
    rows, executed_sql = _validate_and_run(
        sql, layer, constraints, db_path=db_path, timeout_s=timeout_s
    )
    facts: list[dict[str, Any]] = []
    notes: list[str] = []
    unit = _metric_unit(layer, metric_name)
    label = _metric_label(layer, metric_name)
    anomaly_indices: set[int] = set()
    volatility_pct: float | None = None

    if rows and grain in rows[0] and metric_name in rows[0]:
        frame = pd.DataFrame(rows)
        numeric_series = pd.to_numeric(frame[metric_name], errors="coerce").dropna()
        if len(numeric_series) >= 3 and numeric_series.mean() != 0:
            volatility_pct = float(numeric_series.std(ddof=0) / abs(numeric_series.mean()) * 100.0)
        if len(frame) >= 4:
            ordered = frame.sort_values(grain).reset_index(drop=True)
            points = detect_anomalies(
                ordered,
                time_col=grain,
                metric_col=metric_name,
                window=min(7, len(ordered)),
                threshold=2.0,
            )
            for pt in points:
                t_val = _json_safe(pt.get("time", pt.get("index")))
                anomaly_indices.add(int(pt.get("index", -1)))
                facts.append(
                    _normalize_fact(
                        f"anomaly_{metric_name}_{t_val}",
                        (
                            f"{pt.get('direction')} in {label} on {t_val}: "
                            f"{float(pt.get('value', 0.0)):,.2f} (z={pt.get('score')})"
                        ),
                        pt.get("value"),
                        unit,
                        int(panel["id"]),
                        "detect_anomalies",
                        time=t_val,
                        score=pt.get("score"),
                        direction=pt.get("direction"),
                    )
                )
            for idx, row in enumerate(rows):
                row["is_anomaly"] = idx in anomaly_indices
            if points:
                notes.append(f"Detected {len(points)} anomaly point(s) in {label} by {grain}.")

        if not numeric_series.empty:
            hi_idx = int(frame[metric_name].astype(float).idxmax())
            lo_idx = int(frame[metric_name].astype(float).idxmin())
            hi_val = float(frame.loc[hi_idx, metric_name])
            lo_val = float(frame.loc[lo_idx, metric_name])
            takeaway = (
                f"{label} ranged from {lo_val:,.2f} ({frame.loc[lo_idx, grain]}) "
                f"to {hi_val:,.2f} ({frame.loc[hi_idx, grain]})"
            )
            if anomaly_indices:
                takeaway += f" with {len(anomaly_indices)} anomaly marker(s)"
            takeaway += "."
        else:
            takeaway = f"Returned {len(rows)} {grain}ly point(s) for {label}."
    else:
        takeaway = f"No trend data returned for {label}."

    columns = list(rows[0].keys()) if rows else [grain, metric_name]
    return {
        "id": int(panel["id"]),
        "type": panel["type"],
        "title": str(panel.get("title") or ""),
        "takeaway": takeaway,
        "metrics": metrics,
        "by": grain,
        "columns": columns,
        "rows": rows,
        "display_rows": _display_rows(rows),
        "sql": sql,
        "executed_sql": executed_sql,
        "status": "ok",
        "error": None,
        "plan_id": panel.get("plan_id"),
        "mode": panel.get("mode"),
        "sql_path": "builder",
        "facts": facts,
        "notes": notes,
        "volatility_pct": volatility_pct,
        "full_breakdown": False,
    }


def _execute_breakdown(
    panel: dict[str, Any],
    layer: SemanticLayer,
    db_path: str,
    timeout_s: float,
) -> dict[str, Any]:
    metrics = list(panel.get("metrics") or [])
    metric_name = metrics[0]
    dim_name = panel.get("by")
    dim = _dimension(layer, dim_name)
    if dim is None:
        return _failed_panel(panel, f"unknown dimension {dim_name!r}")
    constraints = _window_constraints(
        list(panel.get("base_constraints") or []),
        panel.get("window"),
        dimension=dim,
    )
    sql = build_sql(
        layer,
        {"metrics": [metric_name], "dimensions": [dim.name]},
        constraints,
        question="",
    )
    if not sql:
        return _failed_panel(panel, f"could not build SQL for breakdown by {dim.name}")
    all_rows, executed_sql = _validate_and_run(
        sql, layer, constraints, db_path=db_path, timeout_s=timeout_s
    )
    limit = panel.get("limit")
    is_full = limit is None or len(all_rows) <= int(limit)
    rows = all_rows[: int(limit)] if limit is not None else all_rows
    label = _metric_label(layer, metric_name)
    unit = _metric_unit(layer, metric_name)
    facts: list[dict[str, Any]] = []
    if rows and metric_name in rows[0]:
        top = rows[0]
        seg = top.get(dim.column)
        val = float(top.get(metric_name) or 0.0)
        takeaway = f"Top {dim.label or dim.name}: {seg} ({val:,.2f} {unit}).".replace(" ).", ").")
        facts.append(
            _normalize_fact(
                f"top_{dim.name}_{metric_name}",
                takeaway,
                val,
                unit,
                int(panel["id"]),
                "breakdown",
                dimension=dim.name,
                column=dim.column,
                segment=seg,
            )
        )
    else:
        takeaway = f"Returned {len(rows)} row(s) for {label} by {dim.name}."
    columns = list(rows[0].keys()) if rows else [dim.column, metric_name]
    return {
        "id": int(panel["id"]),
        "type": panel["type"],
        "title": str(panel.get("title") or ""),
        "takeaway": takeaway,
        "metrics": metrics,
        "by": dim.name,
        "columns": columns,
        "rows": rows,
        "display_rows": _display_rows(rows),
        "sql": sql,
        "executed_sql": executed_sql,
        "status": "ok",
        "error": None,
        "plan_id": panel.get("plan_id"),
        "mode": panel.get("mode"),
        "sql_path": "builder",
        "facts": facts,
        "notes": [],
        "full_breakdown": is_full,
        "full_rows_sum": (
            math.fsum(float(r.get(metric_name) or 0.0) for r in all_rows)
            if all_rows and metric_name in all_rows[0]
            else None
        ),
    }


def _execute_waterfall(
    panel: dict[str, Any],
    layer: SemanticLayer,
    db_path: str,
    timeout_s: float,
) -> dict[str, Any]:
    metrics = list(panel.get("metrics") or [])
    metric_name = metrics[0]
    current_window = panel.get("window")
    previous_window = panel.get("previous_window")
    if previous_window is None:
        return _failed_panel(panel, "waterfall requires a comparison window")
    base_constraints = list(panel.get("base_constraints") or [])
    candidates = list(panel.get("candidate_dimensions") or [])
    if not candidates and panel.get("by"):
        candidates = [str(panel["by"])]
    direction_pref = str(panel.get("direction_preference") or "")
    if not direction_pref:
        q = str(panel.get("question") or "")
        down = bool(re.search(r"\b(?:drop|decline|fall|fell|decrease|down|lower|dip)\b", q, re.IGNORECASE))
        up = bool(re.search(r"\b(?:rise|increase|grow|grew|up|higher|spike|jump)\b", q, re.IGNORECASE))
        if down and not up:
            direction_pref = "down"
        elif up and not down:
            direction_pref = "up"

    best: dict[str, Any] | None = None
    best_score: tuple[int, float, int] = (-1, -1.0, -1)
    max_dims = max(1, int(getattr(settings, "why_max_dimensions", 12)))
    per_query_timeout = max(1.0, min(timeout_s, 10.0))
    premise_highlights: dict[str, dict[str, Any] | None] = {
        "largest_increase": None,
        "largest_decline": None,
    }

    for dim_name in candidates[:max_dims]:
        dim = _dimension(layer, dim_name)
        if dim is None:
            continue
        cur_constraints = _window_constraints(base_constraints, current_window, dimension=dim)
        prev_constraints = _window_constraints(base_constraints, previous_window, dimension=dim)
        cur_sql = build_sql(
            layer, {"metrics": [metric_name], "dimensions": [dim.name]}, cur_constraints, question=""
        )
        prev_sql = build_sql(
            layer, {"metrics": [metric_name], "dimensions": [dim.name]}, prev_constraints, question=""
        )
        if not cur_sql or not prev_sql:
            continue
        try:
            cur_rows, cur_exec = _validate_and_run(
                cur_sql, layer, cur_constraints, db_path=db_path, timeout_s=per_query_timeout
            )
            prev_rows, _ = _validate_and_run(
                prev_sql, layer, prev_constraints, db_path=db_path, timeout_s=per_query_timeout
            )
        except Exception as exc:  # noqa: BLE001 - try next candidate dimension
            logger.debug("waterfall candidate %s failed: %s", dim.name, exc)
            continue
        if not cur_rows and not prev_rows:
            continue
        cur_df = pd.DataFrame(cur_rows) if cur_rows else pd.DataFrame(columns=[dim.column, metric_name])
        prev_df = pd.DataFrame(prev_rows) if prev_rows else pd.DataFrame(columns=[dim.column, metric_name])
        if dim.column not in cur_df.columns and dim.name in cur_df.columns:
            cur_df = cur_df.rename(columns={dim.name: dim.column})
        if dim.column not in prev_df.columns and dim.name in prev_df.columns:
            prev_df = prev_df.rename(columns={dim.name: dim.column})
        try:
            result = driver_analysis(cur_df, prev_df, dim.column, metric_name)
        except (AssertionError, KeyError, TypeError, ValueError) as exc:
            logger.debug("driver_analysis failed for %s: %s", dim.name, exc)
            continue
        contribs = list(result.get("contributions") or [])
        if not contribs:
            continue
        for item in contribs:
            if not isinstance(item, dict):
                continue
            try:
                item_change = float(item.get("change") or 0.0)
            except (TypeError, ValueError):
                continue
            if item_change > 0 and (
                premise_highlights["largest_increase"] is None
                or item_change
                > float(
                    premise_highlights["largest_increase"].get("change") or 0.0
                )
            ):
                premise_highlights["largest_increase"] = {
                    "segment": item.get("segment"),
                    "change": item_change,
                    "dimension": dim.name,
                    "column": dim.column,
                    "current": item.get("current"),
                    "previous": item.get("previous"),
                    "explanatory_share_pct": item.get("explanatory_share_pct"),
                }
            if item_change < 0 and (
                premise_highlights["largest_decline"] is None
                or item_change
                < float(
                    premise_highlights["largest_decline"].get("change") or 0.0
                )
            ):
                premise_highlights["largest_decline"] = {
                    "segment": item.get("segment"),
                    "change": item_change,
                    "dimension": dim.name,
                    "column": dim.column,
                    "current": item.get("current"),
                    "previous": item.get("previous"),
                    "explanatory_share_pct": item.get("explanatory_share_pct"),
                }
        top = contribs[0]
        change = float(top.get("change") or 0.0)
        # Rank candidates by matching direction first, then absolute magnitude of top driver.
        matches_dir = 1
        if direction_pref == "down":
            matches_dir = 1 if change < 0 else 0
        elif direction_pref == "up":
            matches_dir = 1 if change > 0 else 0
        multi_seg = 1 if len(contribs) >= 2 else 0
        score = (matches_dir, round(abs(change), 6), multi_seg)
        if score > best_score:
            best_score = score
            best = {
                "dimension": dim,
                "result": result,
                "sql": cur_sql,
                "executed_sql": cur_exec,
            }

    if best is None:
        return _failed_panel(panel, "no candidate dimension produced driver analysis results")

    dim = best["dimension"]
    result = best["result"]
    contribs = _json_safe(result["contributions"])
    # For the waterfall display keep full rows for reconciliation if <= 200; else cap rows returned
    rows = contribs[:200]
    top = contribs[0]
    label = _metric_label(layer, metric_name)
    unit = _metric_unit(layer, metric_name)
    top_dir = "negative" if float(top.get("change") or 0.0) < 0 else "positive"
    share = float(top.get("explanatory_share_pct") or 0.0)
    takeaway = (
        f"{top['segment']} is the largest {top_dir} {dim.name} driver of {label} "
        f"({float(top['change']):+,.2f}; {share:.1f}% of absolute change)."
    )
    facts: list[dict[str, Any]] = []
    for raw_fact in result.get("facts") or []:
        if not isinstance(raw_fact, dict):
            continue
        ev = dict(raw_fact.get("evidence") or {})
        ev["panel_id"] = int(panel["id"])
        ev["dimension"] = dim.name
        ev["column"] = dim.column
        ev["explanatory_share_pct"] = top.get("explanatory_share_pct") if str(raw_fact.get("id", "")).startswith(f"driver_{dim.column}_") else None
        facts.append(
            {
                "id": str(raw_fact.get("id")),
                "label": str(raw_fact.get("label")),
                "value": _json_safe(raw_fact.get("value")),
                "unit": unit,
                "direction": _direction(raw_fact.get("value")),
                "evidence": _json_safe(ev),
            }
        )
    columns = list(rows[0].keys()) if rows else [
        "segment", "current", "previous", "change", "contribution", "share_of_change_pct"
    ]
    full_sum = math.fsum(float(item.get("current") or 0.0) for item in contribs)
    return {
        "id": int(panel["id"]),
        "type": panel["type"],
        "title": f"Top {dim.label or dim.name} drivers of {label} change",
        "takeaway": takeaway,
        "metrics": metrics,
        "by": dim.name,
        "columns": columns,
        "rows": rows,
        "display_rows": _display_rows(rows),
        "sql": best["sql"],
        "executed_sql": best["executed_sql"],
        "status": "ok",
        "error": None,
        "plan_id": panel.get("plan_id"),
        "mode": panel.get("mode"),
        "sql_path": "builder",
        "facts": facts,
        "notes": [],
        "premise_highlights": _json_safe(premise_highlights),
        "full_breakdown": len(contribs) <= 200,
        "full_rows_sum": full_sum,
    }


def _execute_fx_waterfall(
    panel: dict[str, Any],
    layer: SemanticLayer,
    db_path: str,
    timeout_s: float,
) -> dict[str, Any]:
    decomp = dict(panel.get("decomposition") or {})
    local_col = str(decomp.get("local_column") or "")
    fx_col = str(decomp.get("fx_column") or "")
    dim = _dimension(layer, panel.get("by"))
    if dim is None or not local_col or not fx_col:
        return _failed_panel(panel, "FX decomposition hint is incomplete")
    current_window = panel.get("window")
    previous_window = panel.get("previous_window")
    if previous_window is None:
        return _failed_panel(panel, "FX decomposition requires a comparison window")
    base_constraints = list(panel.get("base_constraints") or [])
    cur_constraints = _window_constraints(base_constraints, current_window, dimension=dim)
    prev_constraints = _window_constraints(base_constraints, previous_window, dimension=dim)
    cur_sql, cur_needed = _build_fx_sql(layer, dim, local_col, fx_col, cur_constraints)
    prev_sql, prev_needed = _build_fx_sql(layer, dim, local_col, fx_col, prev_constraints)
    if not cur_sql or not prev_sql:
        return _failed_panel(panel, "could not build FX decomposition SQL")
    cur_rows, cur_exec = _validate_and_run(
        cur_sql,
        layer,
        cur_constraints,
        db_path=db_path,
        timeout_s=timeout_s,
        needed_tables=cur_needed,
    )
    prev_rows, _ = _validate_and_run(
        prev_sql,
        layer,
        prev_constraints,
        db_path=db_path,
        timeout_s=timeout_s,
        needed_tables=prev_needed,
    )
    cur_df = pd.DataFrame(cur_rows) if cur_rows else pd.DataFrame(columns=[dim.column, local_col, fx_col])
    prev_df = pd.DataFrame(prev_rows) if prev_rows else pd.DataFrame(columns=[dim.column, local_col, fx_col])
    result = fx_decomposition(cur_df, prev_df, dim.column, local_col, fx_col)
    effects = result["effects"]
    metric_name = (panel.get("metrics") or [""])[0]
    unit = _metric_unit(layer, metric_name)
    rows = _json_safe(
        [
            {"component": "Local-currency effect", "effect": effects["local_effect"], "unit": unit},
            {"component": "FX-rate effect", "effect": effects["fx_effect"], "unit": unit},
            {"component": "Total change", "effect": result["total_change"], "unit": unit},
        ]
    )
    takeaway = (
        f"Local-currency effect: {effects['local_effect']:+,.2f} {unit}; "
        f"FX effect: {effects['fx_effect']:+,.2f} {unit}."
    )
    facts: list[dict[str, Any]] = []
    for raw_fact in result.get("facts") or []:
        ev = dict(raw_fact.get("evidence") or {})
        ev["panel_id"] = int(panel["id"])
        facts.append(
            {
                "id": str(raw_fact.get("id")),
                "label": str(raw_fact.get("label")),
                "value": _json_safe(raw_fact.get("value")),
                "unit": unit,
                "direction": _direction(raw_fact.get("value")),
                "evidence": _json_safe(ev),
            }
        )
    return {
        "id": int(panel["id"]),
        "type": panel["type"],
        "title": str(panel.get("title") or ""),
        "takeaway": takeaway,
        "metrics": list(panel.get("metrics") or []),
        "by": dim.name,
        "columns": ["component", "effect", "unit"],
        "rows": rows,
        "display_rows": _display_rows(rows),
        "sql": cur_sql,
        "executed_sql": cur_exec,
        "status": "ok",
        "error": None,
        "plan_id": panel.get("plan_id"),
        "mode": panel.get("mode"),
        "sql_path": "builder",
        "facts": facts,
        "notes": [],
        "full_breakdown": False,
    }


def _execute_compare_breakdown(
    panel: dict[str, Any],
    layer: SemanticLayer,
    db_path: str,
    timeout_s: float,
) -> dict[str, Any]:
    metrics = list(panel.get("metrics") or [])
    metric_name = metrics[0]
    dim = _dimension(layer, panel.get("by"))
    if dim is None:
        return _failed_panel(panel, f"unknown dimension {panel.get('by')!r}")
    base_constraints = list(panel.get("base_constraints") or [])
    cur_constraints = _window_constraints(base_constraints, panel.get("window"), dimension=dim)
    prev_constraints = _window_constraints(base_constraints, panel.get("previous_window"), dimension=dim)
    cur_sql = build_sql(
        layer, {"metrics": [metric_name], "dimensions": [dim.name]}, cur_constraints, question=""
    )
    prev_sql = build_sql(
        layer, {"metrics": [metric_name], "dimensions": [dim.name]}, prev_constraints, question=""
    )
    if not cur_sql or not prev_sql:
        return _failed_panel(panel, f"could not build compare SQL for {dim.name}")
    cur_rows, cur_exec = _validate_and_run(
        cur_sql, layer, cur_constraints, db_path=db_path, timeout_s=timeout_s
    )
    prev_rows, _ = _validate_and_run(
        prev_sql, layer, prev_constraints, db_path=db_path, timeout_s=timeout_s
    )
    cur_map = {str(r.get(dim.column)): float(r.get(metric_name) or 0.0) for r in cur_rows}
    prev_map = {str(r.get(dim.column)): float(r.get(metric_name) or 0.0) for r in prev_rows}
    segments = sorted(set(cur_map) | set(prev_map))
    merged: list[dict[str, Any]] = []
    for seg in segments:
        cv = cur_map.get(seg, 0.0)
        pv = prev_map.get(seg, 0.0)
        comp = compare_periods(cv, pv)
        merged.append(
            _json_safe(
                {
                    "segment": seg,
                    "current": comp.current,
                    "previous": comp.previous,
                    "abs_change": comp.abs_change,
                    "pct_change": comp.pct_change,
                }
            )
        )
    merged.sort(key=lambda r: (-abs(float(r["abs_change"])), str(r["segment"])))
    limit = panel.get("limit")
    rows = merged[: int(limit)] if limit is not None else merged
    full_sum = math.fsum(float(r["current"]) for r in merged)
    label = _metric_label(layer, metric_name)
    unit = _metric_unit(layer, metric_name)
    if rows:
        top = rows[0]
        takeaway = (
            f"Largest {dim.name} swing in {label}: {top['segment']} "
            f"({float(top['abs_change']):+,.2f} {unit})."
        )
    else:
        takeaway = f"No comparison rows returned for {label} by {dim.name}."
    return {
        "id": int(panel["id"]),
        "type": panel["type"],
        "title": str(panel.get("title") or ""),
        "takeaway": takeaway,
        "metrics": metrics,
        "by": dim.name,
        "columns": ["segment", "current", "previous", "abs_change", "pct_change"],
        "rows": rows,
        "display_rows": _display_rows(rows),
        "sql": cur_sql,
        "executed_sql": cur_exec,
        "status": "ok",
        "error": None,
        "plan_id": panel.get("plan_id"),
        "mode": panel.get("mode"),
        "sql_path": "builder",
        "facts": [],
        "notes": [],
        "full_breakdown": limit is None or len(merged) <= int(limit),
        "full_rows_sum": full_sum,
    }


def execute_single_panel(
    panel: dict[str, Any],
    layer: SemanticLayer,
    *,
    db_path: str | None = None,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Execute one planned panel deterministically; never raises."""
    effective_db = db_path or settings.db_path
    effective_timeout = float(timeout_s or panel.get("panel_timeout_s") or settings.dashboard_panel_timeout_s)
    mode = str(panel.get("mode") or "")
    try:
        if mode in {"kpi", "compare_kpi"}:
            return _execute_kpi(panel, layer, effective_db, effective_timeout)
        if mode == "trend":
            return _execute_trend(panel, layer, effective_db, effective_timeout)
        if mode in {"breakdown", "table"}:
            return _execute_breakdown(panel, layer, effective_db, effective_timeout)
        if mode == "waterfall":
            return _execute_waterfall(panel, layer, effective_db, effective_timeout)
        if mode == "fx_waterfall":
            return _execute_fx_waterfall(panel, layer, effective_db, effective_timeout)
        if mode in {"compare_bar", "compare_table"}:
            return _execute_compare_breakdown(panel, layer, effective_db, effective_timeout)
        return _failed_panel(panel, f"unsupported panel mode {mode!r}")
    except Exception as exc:  # noqa: BLE001 - isolate panel failure
        logger.warning("panel %s (%s) failed: %s", panel.get("id"), mode, exc)
        return _failed_panel(panel, str(exc))
