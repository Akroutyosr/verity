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

from verity.analytics.anomalies import detect_level_shifts
from verity.analytics.drivers import (
    driver_analysis,
    driver_dispersion,
    fx_decomposition,
    volume_basket_decomposition,
)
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
        if not math.isfinite(f):
            return None
        return 0.0 if abs(f) < 1e-9 else f
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return 0.0 if abs(value) < 1e-9 else value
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
        return value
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
        if abs(num) < 0.005:
            num = 0.0
        if "pct" in column.lower():
            return "0.0%" if num == 0.0 else f"{num:+.1f}%"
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


def _dim_label(dim: Dimension) -> str:
    if dim.label:
        return dim.label
    return dim.name.replace("_", " ").title()


def _dim_label_lower(dim: Dimension) -> str:
    return _dim_label(dim).lower()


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
        if c.get("kind") in {"categorical", "entity"}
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
        "omitted": False,
    }


def _omitted_panel(
    panel: dict[str, Any],
    note: str,
    *,
    facts: list[dict[str, Any]] | None = None,
    premise_highlights: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "id": int(panel["id"]),
        "type": panel["type"],
        "title": str(panel.get("title") or ""),
        "takeaway": "",
        "metrics": list(panel.get("metrics") or []),
        "by": panel.get("by"),
        "columns": [],
        "rows": [],
        "display_rows": [],
        "sql": "",
        "executed_sql": "",
        "status": "ok",
        "omitted": True,
        "error": None,
        "plan_id": panel.get("plan_id"),
        "mode": panel.get("mode"),
        "sql_path": "builder",
        "facts": list(facts or []),
        "notes": [note] if note else [],
        "full_breakdown": False,
    }
    if premise_highlights is not None:
        result["premise_highlights"] = _json_safe(premise_highlights)
    return result


def _window_short(window: dict[str, Any] | None) -> str:
    if not window:
        return ""
    label = str(window.get("label") or "").strip()
    if label:
        return label
    start = str(window.get("start") or "")[:10]
    end = str(window.get("end") or "")[:10]
    if start and end:
        from verity.dashboard.planner import format_window_label

        try:
            return format_window_label(date.fromisoformat(start), date.fromisoformat(end))
        except ValueError:
            return f"{start} to {end}"
    return start or end


def _time_value_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        try:
            return pd.to_datetime(text).date()
        except (TypeError, ValueError):
            return None


def _combined_trend_window(
    current_window: dict[str, Any] | None,
    previous_window: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if current_window is None:
        return dict(previous_window) if previous_window else None
    if previous_window is None:
        return dict(current_window)
    starts = [str(w.get("start") or "") for w in (previous_window, current_window) if w.get("start")]
    ends = [str(w.get("end") or "") for w in (previous_window, current_window) if w.get("end")]
    combined = dict(current_window)
    if starts:
        combined["start"] = min(starts)
    if ends:
        combined["end"] = max(ends)
    if starts and ends:
        combined["label"] = f"{min(starts)[:10]} to {max(ends)[:10]}"
    return combined


def _hierarchy_excluded_names(
    layer: SemanticLayer,
    base_constraints: list[dict[str, Any]],
) -> set[str]:
    filtered_cols = {
        (str(c.get("table") or "").lower(), str(c.get("column") or "").lower())
        for c in base_constraints
        if c.get("kind") in {"categorical", "entity"}
        and c.get("table")
        and c.get("column")
    }
    excluded: set[str] = set()
    for dim in layer.dimensions:
        if (dim.table.lower(), dim.column.lower()) in filtered_cols:
            excluded.add(dim.name)
    for hierarchy in layer.dashboard.dimension_hierarchies:
        for idx, name in enumerate(hierarchy):
            dim = _dimension(layer, name)
            if dim and (dim.table.lower(), dim.column.lower()) in filtered_cols:
                for ancestor in hierarchy[: idx + 1]:
                    excluded.add(ancestor)
    return excluded


def _qualified_driver_dimensions(
    layer: SemanticLayer,
    candidates: list[str],
    base_constraints: list[dict[str, Any]],
) -> list[str]:
    excluded = _hierarchy_excluded_names(layer, base_constraints)
    result: list[str] = []
    seen: set[str] = set()
    for name in candidates:
        if name in seen or name in excluded:
            continue
        dim = _dimension(layer, name)
        if dim is None or dim.role == "end":
            continue
        seen.add(name)
        result.append(name)
    return result


def _direction_preference_from_panel(panel: dict[str, Any]) -> str:
    pref = str(panel.get("direction_preference") or "").strip().lower()
    if pref in {"up", "down"}:
        return pref
    q = str(panel.get("question") or "")
    down = bool(
        re.search(
            r"\b(?:drop|decline|fall|fell|decrease|down|lower|dip|slump|shrink)\b",
            q,
            re.IGNORECASE,
        )
    )
    up = bool(
        re.search(
            r"\b(?:rise|increase|grow|grew|up|higher|spike|jump|surge|gain)\b",
            q,
            re.IGNORECASE,
        )
    )
    if down and not up:
        return "down"
    if up and not down:
        return "up"
    return ""


def _rank_driver_candidates(
    layer: SemanticLayer,
    metric_name: str,
    current_window: dict[str, Any] | None,
    previous_window: dict[str, Any] | None,
    base_constraints: list[dict[str, Any]],
    candidate_dimensions: list[str],
    *,
    db_path: str,
    timeout_s: float,
    direction_preference: str = "",
) -> dict[str, Any]:
    premise_highlights: dict[str, dict[str, Any] | None] = {
        "largest_increase": None,
        "largest_decline": None,
    }
    if previous_window is None:
        return {
            "candidates": [],
            "premise_highlights": premise_highlights,
            "notes": ["Driver ranking requires a comparison window."],
        }
    qualified = _qualified_driver_dimensions(layer, candidate_dimensions, base_constraints)
    min_segments = max(2, int(getattr(settings, "dashboard_min_driver_segments", 2)))
    min_dispersion = float(getattr(settings, "dashboard_min_dispersion", 0.25))
    top_size = max(1, int(getattr(settings, "dashboard_top_driver_segments", 3)))
    per_query_timeout = max(1.0, min(timeout_s, 10.0))

    ranked: list[dict[str, Any]] = []
    checked_dimensions: list[dict[str, Any]] = []
    for order, dim_name in enumerate(qualified):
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
            logger.debug("driver candidate %s failed: %s", dim.name, exc)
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
                or item_change > float(premise_highlights["largest_increase"].get("change") or 0.0)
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
                or item_change < float(premise_highlights["largest_decline"].get("change") or 0.0)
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

        abs_changes = sorted(
            (abs(float(c.get("change") or 0.0)) for c in contribs if isinstance(c, dict)),
            reverse=True,
        )
        total_abs = math.fsum(abs_changes)
        if len(contribs) < min_segments or total_abs <= 1e-12:
            continue
        top_abs = math.fsum(abs_changes[:top_size])
        disp_info = driver_dispersion(contribs)
        dispersion = float(disp_info["dispersion"])
        checked_dimensions.append(
            {
                "dimension": dim.name,
                "label": dim.label or dim.name.replace("_", " "),
                "n_segments": int(disp_info["n_segments"]),
                "dispersion": round(dispersion, 6),
                "min_pct_change": disp_info["min_pct_change"],
                "max_pct_change": disp_info["max_pct_change"],
                "same_direction": bool(disp_info["same_direction"]),
            }
        )
        top_change = float(contribs[0].get("change") or 0.0)
        if direction_preference == "down":
            if top_change < 0:
                matches_dir = 2
            elif any(float(c.get("change") or 0.0) < 0 for c in contribs if isinstance(c, dict)):
                matches_dir = 1
            else:
                matches_dir = 0
        elif direction_preference == "up":
            if top_change > 0:
                matches_dir = 2
            elif any(float(c.get("change") or 0.0) > 0 for c in contribs if isinstance(c, dict)):
                matches_dir = 1
            else:
                matches_dir = 0
        else:
            matches_dir = 2
        ranked.append(
            {
                "dimension": dim,
                "result": result,
                "sql": cur_sql,
                "executed_sql": cur_exec,
                "dispersion": dispersion,
                "dispersion_info": disp_info,
                "top_abs": top_abs,
                "matches_dir": matches_dir,
                "order": order,
            }
        )

    ranked.sort(
        key=lambda item: (
            -int(item["matches_dir"]),
            -round(float(item["dispersion"]), 6),
            int(item["order"]),
        )
    )
    broad_based = bool(ranked) and max(float(item["dispersion"]) for item in ranked) < min_dispersion
    notes: list[str] = []
    if not ranked:
        notes.append(
            f"No driver dimension had at least {min_segments} segments with a non-zero change."
        )
    return {
        "candidates": ranked,
        "checked_dimensions": checked_dimensions,
        "broad_based": broad_based,
        "min_dispersion": min_dispersion,
        "premise_highlights": premise_highlights,
        "notes": notes,
    }


def _build_volume_basket_sql(
    layer: SemanticLayer,
    dimension: Dimension,
    revenue_col: str,
    volume_col: str,
    fx_col: str | None,
    constraints: list[dict[str, Any]],
) -> tuple[str | None, set[str]]:
    if not (
        _SAFE_IDENT_RE.match(revenue_col)
        and _SAFE_IDENT_RE.match(volume_col)
        and _SAFE_IDENT_RE.match(dimension.column)
        and (fx_col is None or _SAFE_IDENT_RE.match(fx_col))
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

    rev_expr = (
        f"SUM({base}.{revenue_col} * {base}.{fx_col})"
        if fx_col
        else f"SUM({base}.{revenue_col})"
    )
    sql = (
        f"SELECT {dimension.table}.{dimension.column} AS {dimension.column}, "
        f"{rev_expr} AS revenue_value, "
        f"SUM({base}.{volume_col}) AS volume_value "
        f"FROM {base}"
    )
    if join_clauses:
        sql += " " + " ".join(join_clauses)
    if predicates:
        sql += " WHERE " + " AND ".join(predicates)
    sql += " GROUP BY 1 ORDER BY 2 DESC, 1 ASC"
    return sql, joined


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
    current_window = panel.get("window")
    previous_window = panel.get("previous_window")
    combined_window = _combined_trend_window(current_window, previous_window)
    constraints = _window_constraints(
        list(panel.get("base_constraints") or []),
        combined_window,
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

    windows_meta: list[dict[str, Any]] = []
    boundary_date: str | None = None
    boundary_meta: dict[str, Any] | None = None
    if previous_window is not None:
        windows_meta.append(
            {
                "role": "comparison",
                "label": _window_short(previous_window),
                "start": str(previous_window.get("start") or "")[:10],
                "end": str(previous_window.get("end") or "")[:10],
            }
        )
    if current_window is not None:
        windows_meta.append(
            {
                "role": "current",
                "label": _window_short(current_window),
                "start": str(current_window.get("start") or "")[:10],
                "end": str(current_window.get("end") or "")[:10],
            }
        )
    if previous_window is not None and current_window is not None and current_window.get("start"):
        boundary_date = str(current_window["start"])[:10]
        boundary_meta = {
            "date": boundary_date,
            "label": "Comparison to current",
            "before": _window_short(previous_window),
            "after": _window_short(current_window),
        }

    if rows and grain in rows[0] and metric_name in rows[0]:
        rows.sort(key=lambda r: str(r.get(grain) or ""))
        cur_start = _time_value_date(current_window.get("start")) if current_window else None
        cur_end = _time_value_date(current_window.get("end")) if current_window else None
        if cur_start is not None and cur_end is not None:
            current_indices = [
                idx
                for idx, row in enumerate(rows)
                if (d := _time_value_date(row.get(grain))) is not None and cur_start <= d < cur_end
            ]
        else:
            current_indices = list(range(len(rows)))
        if not current_indices:
            current_indices = list(range(len(rows)))

        current_rows = [rows[idx] for idx in current_indices]
        current_frame = pd.DataFrame(current_rows).reset_index(drop=True)
        numeric_series = pd.to_numeric(current_frame[metric_name], errors="coerce").dropna()
        if len(numeric_series) >= 3 and numeric_series.mean() != 0:
            volatility_pct = float(numeric_series.std(ddof=0) / abs(numeric_series.mean()) * 100.0)

        points: list[dict[str, Any]] = []
        if len(current_frame) >= 4:
            threshold = float(getattr(settings, "dashboard_anomaly_threshold", 3.0))
            max_points = max(1, int(getattr(settings, "dashboard_max_anomalies", 5)))
            points = detect_level_shifts(
                current_frame,
                time_col=grain,
                metric_col=metric_name,
                threshold=threshold,
                max_points=max_points,
            )
            for pt in points:
                local_idx = int(pt.get("index", -1))
                if 0 <= local_idx < len(current_indices):
                    anomaly_indices.add(current_indices[local_idx])
                t_val = _json_safe(pt.get("time", local_idx))
                direction = str(pt.get("direction") or "flat")
                score = float(pt.get("score") or 0.0)
                val = float(pt.get("value") or 0.0)
                fact = _normalize_fact(
                    f"anomaly_{metric_name}_{t_val}",
                    f"Level shift {direction} in {label} on {t_val}: {val:,.2f} (z={score:+.2f})",
                    val,
                    unit,
                    int(panel["id"]),
                    "detect_level_shifts",
                    time=t_val,
                    score=pt.get("score"),
                    direction=direction,
                    kind=pt.get("kind"),
                )
                fact["direction"] = direction
                facts.append(fact)
            if points:
                notes.append(f"Detected {len(points)} level shift(s) in {label} by {grain}.")

        for idx, row in enumerate(rows):
            row["is_anomaly"] = idx in anomaly_indices

        prev_start = _time_value_date(previous_window.get("start")) if previous_window else None
        prev_end = _time_value_date(previous_window.get("end")) if previous_window else None
        prev_vals: list[float] = []
        if prev_start is not None and prev_end is not None:
            for row in rows:
                d = _time_value_date(row.get(grain))
                if d is not None and prev_start <= d < prev_end:
                    val_num = pd.to_numeric(row.get(metric_name), errors="coerce")
                    if pd.notna(val_num):
                        prev_vals.append(float(val_num))
        cur_vals = [float(v) for v in numeric_series.tolist()]
        grain_word = {
            "day": "Daily",
            "week": "Weekly",
            "month": "Monthly",
            "quarter": "Quarterly",
            "year": "Yearly",
        }.get(grain.lower(), grain.title())
        parts: list[str] = []
        if prev_vals and cur_vals:
            prev_avg = math.fsum(prev_vals) / len(prev_vals)
            cur_avg = math.fsum(cur_vals) / len(cur_vals)
            pct = compare_periods(cur_avg, prev_avg).pct_change
            pct_str = f" ({pct:+.1f}%)" if pct is not None else ""
            parts.append(
                f"{grain_word} {label} averaged {prev_avg:,.2f} in the comparison period "
                f"and {cur_avg:,.2f} in the current period{pct_str}."
            )
        elif cur_vals:
            cur_avg = math.fsum(cur_vals) / len(cur_vals)
            parts.append(f"{grain_word} {label} averaged {cur_avg:,.2f} in the current period.")
        if points:
            strongest = max(points, key=lambda pt: abs(float(pt.get("score") or 0.0)))
            s_dir = str(strongest.get("direction") or "flat")
            s_time = strongest.get("time", strongest.get("index"))
            s_val = float(strongest.get("value") or 0.0)
            s_score = float(strongest.get("score") or 0.0)
            parts.append(
                f"Strongest level shift {s_dir} on {s_time}: {s_val:,.2f} (z={s_score:+.2f})."
            )
        takeaway = " ".join(parts) if parts else f"Returned {len(rows)} {grain}ly point(s) for {label}."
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
        "windows": _json_safe(windows_meta),
        "boundary_date": boundary_date,
        "boundary": _json_safe(boundary_meta),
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
        "breakdown_segments": len(all_rows),
        "full_rows_sum": (
            math.fsum(float(r.get(metric_name) or 0.0) for r in all_rows)
            if all_rows and metric_name in all_rows[0]
            else None
        ),
    }


def _broad_based_fact_text(
    *,
    dim_label: str,
    change_word: str,
    total_change: float,
    min_pct: float | None,
    max_pct: float | None,
    same_dir: bool,
    n_checked: int,
    uniform_spread_pct: float,
) -> tuple[str, str, bool, float | None]:
    """Return ``(sentence, headline_mode, uniform, spread_pct)``."""
    spread_pct: float | None = None
    uniform = False
    if min_pct is not None and max_pct is not None:
        spread_pct = max_pct - min_pct
        uniform = spread_pct <= uniform_spread_pct

    if not same_dir:
        return (
            f"No single segment explains the change ({n_checked} dimensions checked).",
            "no_single_driver",
            False,
            spread_pct,
        )
    if uniform and min_pct is not None and max_pct is not None:
        text = (
            f"The {change_word} was broad-based: every {dim_label} segment moved in "
            f"the same direction by similar proportions ({min_pct:+.1f}% to {max_pct:+.1f}%)."
        )
        return text, "broad_based_uniform", True, spread_pct
    verb = "declined" if total_change < 0 else "increased" if total_change > 0 else "moved"
    if min_pct is not None and max_pct is not None:
        text = (
            f"The {change_word} was broad-based: every {dim_label} segment {verb} "
            f"(from {min_pct:+.1f}% to {max_pct:+.1f}%), with no segment standing out "
            "from the overall change."
        )
        return text, "broad_based_same_dir", False, spread_pct
    text = (
        f"The {change_word} was broad-based: every {dim_label} segment {verb}, "
        "with no segment standing out from the overall change."
    )
    return text, "broad_based_same_dir", False, spread_pct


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
    direction_pref = _direction_preference_from_panel(panel)
    rank_index = max(0, int(panel.get("rank_index") or 0))
    ranked_info = _rank_driver_candidates(
        layer,
        metric_name,
        current_window,
        previous_window,
        base_constraints,
        candidates,
        db_path=db_path,
        timeout_s=timeout_s,
        direction_preference=direction_pref,
    )
    ranked = ranked_info["candidates"]
    premise_highlights = ranked_info["premise_highlights"] if rank_index == 0 else None
    if ranked_info.get("broad_based") and ranked:
        best = ranked[0]
        dim = best["dimension"]
        disp_info = best["dispersion_info"]
        min_disp = float(ranked_info["min_dispersion"])
        min_pct = disp_info.get("min_pct_change")
        max_pct = disp_info.get("max_pct_change")
        total_change = float(disp_info.get("total_change") or 0.0)
        change_word = "decline" if total_change < 0 else "increase" if total_change > 0 else "change"
        dim_label = _dim_label_lower(dim)
        same_dir = bool(disp_info.get("same_direction"))
        checked = list(ranked_info.get("checked_dimensions") or [])
        n_checked = len(checked) or len(ranked)
        uniform_spread = float(getattr(settings, "dashboard_uniform_spread_pct", 15.0))
        sentence, headline_mode, uniform, spread_pct = _broad_based_fact_text(
            dim_label=dim_label,
            change_word=change_word,
            total_change=total_change,
            min_pct=min_pct,
            max_pct=max_pct,
            same_dir=same_dir,
            n_checked=n_checked,
            uniform_spread_pct=uniform_spread,
        )
        if same_dir:
            note = (
                f"Waterfall omitted: change was broad-based across all {n_checked} "
                f"qualified dimensions (max dispersion {float(best['dispersion']):.3f} < {min_disp:.2f})."
            )
        else:
            note = (
                f"Waterfall omitted: no single segment explains the change across "
                f"{n_checked} qualified dimensions (max dispersion {float(best['dispersion']):.3f} < {min_disp:.2f})."
            )
        emitted_facts: list[dict[str, Any]] = []
        if rank_index == 0:
            metric_unit = _metric_unit(layer, metric_name)
            emitted_facts.append(
                _normalize_fact(
                    "broad_based_change",
                    sentence,
                    round(float(best["dispersion"]), 6),
                    metric_unit,
                    int(panel["id"]),
                    "driver_dispersion",
                    dimensions_checked=checked,
                    dimensions_checked_count=n_checked,
                    best_dimension=dim.name,
                    best_dimension_label=dim_label,
                    best_dispersion=round(float(best["dispersion"]), 6),
                    min_dispersion=min_disp,
                    min_pct_change=min_pct,
                    max_pct_change=max_pct,
                    spread_pct=round(spread_pct, 4) if spread_pct is not None else None,
                    uniform=uniform,
                    uniform_spread_pct=uniform_spread,
                    same_direction=same_dir,
                    headline_mode=headline_mode,
                    change_direction="down" if total_change < 0 else "up" if total_change > 0 else "flat",
                )
            )
        return _omitted_panel(
            panel,
            note,
            facts=emitted_facts,
            premise_highlights=premise_highlights,
        )
    if len(ranked) <= rank_index:
        if rank_index == 0:
            note = (
                ranked_info["notes"][0]
                if ranked_info["notes"]
                else "No qualifying driver dimension produced waterfall results."
            )
        else:
            note = (
                f"Only {len(ranked)} qualifying driver dimension(s) available; "
                f"omitted waterfall {rank_index + 1}."
            )
        return _omitted_panel(
            panel,
            note,
            premise_highlights=premise_highlights,
        )

    best = ranked[rank_index]
    dim = best["dimension"]
    result = best["result"]
    contribs = _json_safe(result["contributions"])
    rows = contribs[:200]
    top = contribs[0]
    label = _metric_label(layer, metric_name)
    unit = _metric_unit(layer, metric_name)
    unit_suffix = f" {unit}" if unit else ""
    dim_label_lower = _dim_label_lower(dim)
    top_dir = "negative" if float(top.get("change") or 0.0) < 0 else "positive"
    share = float(top.get("explanatory_share_pct") or 0.0)
    takeaway = (
        f"{top['segment']} is the largest {top_dir} {dim_label_lower} driver of {label} "
        f"({float(top['change']):+,.2f}{unit_suffix}; {share:.1f}% of absolute change)."
    )
    facts: list[dict[str, Any]] = []
    for raw_fact in result.get("facts") or []:
        if not isinstance(raw_fact, dict):
            continue
        ev = dict(raw_fact.get("evidence") or {})
        ev["panel_id"] = int(panel["id"])
        ev["dimension"] = dim.name
        ev["dimension_label"] = _dim_label(dim)
        ev["column"] = dim.column
        ev["dispersion"] = round(float(best["dispersion"]), 6)
        ev["explanatory_share_pct"] = (
            top.get("explanatory_share_pct")
            if str(raw_fact.get("id", "")).startswith(f"driver_{dim.column}_")
            else None
        )
        raw_label = str(raw_fact.get("label") or "")
        clean_label = raw_label.replace(metric_name, label).replace(dim.column, dim_label_lower)
        facts.append(
            {
                "id": str(raw_fact.get("id")),
                "label": clean_label,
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
    windows_meta = [
        {"role": "comparison", "label": _window_short(previous_window)},
        {"role": "current", "label": _window_short(current_window)},
    ]
    return {
        "id": int(panel["id"]),
        "type": panel["type"],
        "title": f"Top {_dim_label(dim)} drivers of {label} change",
        "takeaway": takeaway,
        "metrics": metrics,
        "by": dim.name,
        "columns": columns,
        "rows": rows,
        "display_rows": _display_rows(rows),
        "sql": best["sql"],
        "executed_sql": best["executed_sql"],
        "status": "ok",
        "omitted": False,
        "error": None,
        "plan_id": panel.get("plan_id"),
        "mode": panel.get("mode"),
        "sql_path": "builder",
        "facts": facts,
        "notes": [],
        "premise_highlights": _json_safe(premise_highlights) if premise_highlights is not None else None,
        "windows": _json_safe(windows_meta),
        "breakdown_segments": len(contribs),
        "full_breakdown": len(contribs) <= 200,
        "full_rows_sum": full_sum,
    }


def _execute_delta_table(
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
        return _omitted_panel(panel, "Delta table requires a comparison window.")
    base_constraints = list(panel.get("base_constraints") or [])
    candidates = list(panel.get("candidate_dimensions") or [])
    if not candidates and panel.get("by"):
        candidates = [str(panel["by"])]
    direction_pref = _direction_preference_from_panel(panel)
    ranked_info = _rank_driver_candidates(
        layer,
        metric_name,
        current_window,
        previous_window,
        base_constraints,
        candidates,
        db_path=db_path,
        timeout_s=timeout_s,
        direction_preference=direction_pref,
    )
    ranked = ranked_info["candidates"]
    if not ranked:
        note = (
            ranked_info["notes"][0]
            if ranked_info["notes"]
            else "No multi-segment driver dimension available for delta table."
        )
        return _omitted_panel(panel, note)

    best = ranked[0]
    dim = best["dimension"]
    dim_label_lower = _dim_label_lower(dim)
    contribs = list(best["result"].get("contributions") or [])
    delta_notes: list[str] = []
    if ranked_info.get("broad_based"):
        n_checked = len(ranked_info.get("checked_dimensions") or []) or len(ranked)
        delta_notes.append(
            f"No single segment explains the change across {n_checked} dimensions checked "
            f"(best: {dim_label_lower}, dispersion {float(best['dispersion']):.3f} < "
            f"{float(ranked_info['min_dispersion']):.2f}); see change_pct for uniformity."
        )
    all_rows: list[dict[str, Any]] = []
    for item in contribs:
        if not isinstance(item, dict):
            continue
        cur_val = float(item.get("current") or 0.0)
        prev_val = float(item.get("previous") or 0.0)
        comp = compare_periods(cur_val, prev_val)
        all_rows.append(
            _json_safe(
                {
                    "segment": str(item.get("segment")),
                    "current": comp.current,
                    "previous": comp.previous,
                    "change": comp.abs_change,
                    "change_pct": comp.pct_change,
                }
            )
        )
    all_rows.sort(key=lambda r: (float(r.get("change") or 0.0), str(r.get("segment") or "")))
    limit = int(panel.get("limit") or 20)
    rows = all_rows[:limit]
    full_sum = math.fsum(float(r.get("current") or 0.0) for r in all_rows)
    label = _metric_label(layer, metric_name)
    unit = _metric_unit(layer, metric_name)
    cur_label = _window_short(current_window)
    declines = [r for r in all_rows if float(r.get("change") or 0.0) < 0]
    increases = [r for r in all_rows if float(r.get("change") or 0.0) > 0]
    if declines and increases:
        worst = declines[0]
        best_inc = increases[-1]
        takeaway = (
            f"Largest decline: {worst['segment']} ({float(worst['change']):+,.2f} {unit}); "
            f"largest increase: {best_inc['segment']} ({float(best_inc['change']):+,.2f} {unit})."
        )
    elif declines:
        worst = declines[0]
        takeaway = (
            f"All changed {dim_label_lower} segments declined; largest decline: "
            f"{worst['segment']} ({float(worst['change']):+,.2f} {unit})."
        )
    elif increases:
        best_inc = increases[-1]
        takeaway = (
            f"All changed {dim_label_lower} segments increased; largest increase: "
            f"{best_inc['segment']} ({float(best_inc['change']):+,.2f} {unit})."
        )
    else:
        takeaway = f"No {dim_label_lower} segment changed in {label}."

    facts: list[dict[str, Any]] = []
    if declines:
        worst = declines[0]
        facts.append(
            _normalize_fact(
                f"delta_decline_{dim.name}_{worst['segment']}",
                f"Largest {dim_label_lower} decline: {worst['segment']} ({float(worst['change']):+,.2f} {unit})",
                worst["change"],
                unit,
                int(panel["id"]),
                "delta_table",
                dimension=dim.name,
                dimension_label=_dim_label(dim),
                segment=worst["segment"],
                current=worst["current"],
                previous=worst["previous"],
                change_pct=worst["change_pct"],
            )
        )
    if increases:
        best_inc = increases[-1]
        facts.append(
            _normalize_fact(
                f"delta_increase_{dim.name}_{best_inc['segment']}",
                f"Largest {dim_label_lower} increase: {best_inc['segment']} ({float(best_inc['change']):+,.2f} {unit})",
                best_inc["change"],
                unit,
                int(panel["id"]),
                "delta_table",
                dimension=dim.name,
                dimension_label=_dim_label(dim),
                segment=best_inc["segment"],
                current=best_inc["current"],
                previous=best_inc["previous"],
                change_pct=best_inc["change_pct"],
            )
        )
    title_suffix = f" ({cur_label})" if cur_label else ""
    return {
        "id": int(panel["id"]),
        "type": "delta_table",
        "title": f"{label} change by {_dim_label(dim)}{title_suffix}",
        "takeaway": takeaway,
        "metrics": metrics,
        "by": dim.name,
        "columns": ["segment", "current", "previous", "change", "change_pct"],
        "rows": rows,
        "display_rows": _display_rows(rows),
        "sql": best["sql"],
        "executed_sql": best["executed_sql"],
        "status": "ok",
        "omitted": False,
        "error": None,
        "plan_id": panel.get("plan_id"),
        "mode": panel.get("mode"),
        "sql_path": "builder",
        "facts": facts,
        "notes": delta_notes,
        "breakdown_segments": len(all_rows),
        "full_breakdown": len(all_rows) <= limit,
        "full_rows_sum": full_sum,
    }


def _execute_volume_basket(
    panel: dict[str, Any],
    layer: SemanticLayer,
    db_path: str,
    timeout_s: float,
) -> dict[str, Any]:
    decomp = dict(panel.get("decomposition") or {})
    revenue_col = str(decomp.get("revenue_column") or decomp.get("local_column") or "")
    volume_col = str(decomp.get("volume_column") or "")
    fx_col = str(decomp.get("fx_column") or "") or None
    dim = _dimension(layer, panel.get("by"))
    if dim is None or not revenue_col or not volume_col:
        return _failed_panel(panel, "volume_basket decomposition hint is incomplete")
    current_window = panel.get("window")
    previous_window = panel.get("previous_window")
    if previous_window is None:
        return _omitted_panel(panel, "Volume vs basket decomposition requires a comparison window.")
    base_constraints = list(panel.get("base_constraints") or [])
    cur_constraints = _window_constraints(base_constraints, current_window, dimension=dim)
    prev_constraints = _window_constraints(base_constraints, previous_window, dimension=dim)
    cur_sql, cur_needed = _build_volume_basket_sql(
        layer, dim, revenue_col, volume_col, fx_col, cur_constraints
    )
    prev_sql, prev_needed = _build_volume_basket_sql(
        layer, dim, revenue_col, volume_col, fx_col, prev_constraints
    )
    if not cur_sql or not prev_sql:
        return _failed_panel(panel, "could not build volume vs basket decomposition SQL")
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
    cur_df = pd.DataFrame(cur_rows) if cur_rows else pd.DataFrame(columns=[dim.column, "revenue_value", "volume_value"])
    prev_df = pd.DataFrame(prev_rows) if prev_rows else pd.DataFrame(columns=[dim.column, "revenue_value", "volume_value"])
    result = volume_basket_decomposition(cur_df, prev_df, dim.column, "revenue_value", "volume_value")
    effects = result["effects"]
    metric_name = (panel.get("metrics") or [""])[0]
    unit = _metric_unit(layer, metric_name)
    rows = _json_safe(
        [
            {"component": "Volume effect", "effect": effects["volume_effect"], "unit": unit},
            {"component": "Basket effect", "effect": effects["basket_effect"], "unit": unit},
            {"component": "Interaction effect", "effect": effects["interaction_effect"], "unit": unit},
            {"component": "Total change", "effect": result["total_change"], "unit": unit},
        ]
    )
    takeaway = (
        f"Volume effect: {effects['volume_effect']:+,.2f} {unit}; "
        f"basket effect: {effects['basket_effect']:+,.2f} {unit}; "
        f"interaction: {effects['interaction_effect']:+,.2f} {unit}."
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
        "omitted": False,
        "error": None,
        "plan_id": panel.get("plan_id"),
        "mode": panel.get("mode"),
        "sql_path": "builder",
        "facts": facts,
        "notes": [],
        "breakdown_segments": len(result.get("contributions") or []),
        "full_breakdown": False,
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
    fx_effect = float(effects["fx_effect"])
    total_change = float(result["total_change"])
    metric_name = (panel.get("metrics") or [""])[0]
    unit = _metric_unit(layer, metric_name)
    min_share = float(getattr(settings, "dashboard_fx_min_share", 0.05))
    if abs(total_change) > 1e-12:
        share = abs(fx_effect) / abs(total_change)
        significant = share >= min_share
    else:
        share = 0.0
        significant = abs(fx_effect) > 1e-9
    if not significant:
        shown_fx = 0.0 if abs(fx_effect) < 0.005 else fx_effect
        unit_suffix = f" {unit}" if unit else ""
        label = f"FX effect is negligible ({shown_fx:+,.2f}{unit_suffix})."
        fact = _normalize_fact(
            "fx_negligible",
            label,
            shown_fx,
            unit,
            int(panel["id"]),
            "fx_decomposition",
            total_change=total_change,
            fx_share=round(share, 6),
            min_share=min_share,
        )
        return _omitted_panel(panel, label, facts=[fact])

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
        "omitted": False,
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
        "breakdown_segments": len(merged),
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
        if mode == "delta_table":
            return _execute_delta_table(panel, layer, effective_db, effective_timeout)
        if mode == "volume_basket":
            return _execute_volume_basket(panel, layer, effective_db, effective_timeout)
        if mode == "fx_waterfall":
            return _execute_fx_waterfall(panel, layer, effective_db, effective_timeout)
        if mode in {"compare_bar", "compare_table"}:
            return _execute_compare_breakdown(panel, layer, effective_db, effective_timeout)
        return _failed_panel(panel, f"unsupported panel mode {mode!r}")
    except Exception as exc:  # noqa: BLE001 - isolate panel failure
        logger.warning("panel %s (%s) failed: %s", panel.get("id"), mode, exc)
        return _failed_panel(panel, str(exc))
