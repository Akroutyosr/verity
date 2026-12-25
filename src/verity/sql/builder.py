"""Deterministic SQL builder for simple single-step semantic-layer requests.

Pure code, no LLM. Returns None whenever the request is not safely expressible.
"""
from __future__ import annotations

import re
from collections import deque
from typing import Any

from verity.config import settings
from verity.resolve.constraints import (
    distinct_dimension_for_question,
    find_dimension_for_key,
    row_count_table_for_question,
)
from verity.resolve.resolver import normalize_tokens
from verity.semantic.schema import Join, Metric, SemanticLayer
from verity.sql.validator import check_conformance, validate_sql

_SIMPLE_FILTER_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(>=|<=|!=|<>|=|>|<)\s*(.+?)\s*$"
)
_ASCENDING_RE = re.compile(
    r"\b(?:ascending|lowest|least|fewest|bottom|smallest)\b", re.IGNORECASE
)
_ALPHABETICAL_RE = re.compile(r"\b(?:alphabetical|alphabetically|by name)\b", re.IGNORECASE)
_UNSUPPORTED_QUESTION_RE = re.compile(
    r"\b(?:"
    r"percentage|percent|pct|ratio|share|change|compared|versus|vs\.?|difference|"
    r"growth|decline|rolling|moving|cumulative|percentile|median|correlation|"
    r"covariance|stddev|variance|previous|prior"
    r")\b"
    r"|\brunning\s+total\b"
    r"|\bsame\s+(?!but\b|except\b|for\b|with\b)[a-z_]+\b"
    r"|\b(?:more|less|greater|fewer)\s+than\s+[+-]?\d"
    r"|\b(?:at\s+least|at\s+most|above|below|exceeding|exceeds|over)\s+[+-]?\d"
    r"|\b[a-z]{4,}est\s+(?:day|week|month|year|hour|date|row|record|item|entity)\b",
    re.IGNORECASE,
)


def _canonical_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for token in normalize_tokens(str(text).replace("_", " ")):
        if token == "avg":
            token = "average"
        if token in {"of", "the", "a", "an", "min", "max"}:
            continue
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        tokens.add(token)
    return tokens


def _metric_mentioned(metric: Metric, question: str) -> bool:
    q_tokens = _canonical_tokens(question)
    if not q_tokens:
        return False
    phrases = [metric.name.replace("_", " "), *metric.synonyms]
    for phrase in phrases:
        tokens = _canonical_tokens(phrase)
        if tokens and tokens <= q_tokens:
            return True
    return False


def _simple_metric(metric: Metric) -> bool:
    expr = str(metric.expression or "").strip()
    if not expr:
        return False
    low = expr.casefold()
    if any(
        tok in f" {low} "
        for tok in (" over ", "case ", "select ", " from ", ";", "--")
    ):
        return False
    return bool(re.match(r"^(?:count|sum|avg|min|max)\s*\(", low))


def _quote_literal(value: Any) -> str:
    text = str(value)
    return "'" + text.replace("'", "''") + "'"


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


def _metric_filter_predicates(metric: Metric) -> list[str]:
    predicates: list[str] = []
    for raw in metric.filters:
        match = _SIMPLE_FILTER_RE.match(str(raw))
        if not match:
            return []
        col, op, val = match.groups()
        predicates.append(f"{metric.table}.{col} {op} {val.strip()}")
    return predicates


def _format_filter_literal(raw: Any) -> str:
    value = str(raw).strip()
    if value.startswith("'") and value.endswith("'"):
        return value
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", value):
        return value
    if value.upper() in {"TRUE", "FALSE", "NULL"}:
        return value.upper()
    return _quote_literal(value)


def _build_request_predicates(
    layer: SemanticLayer,
    metrics: list[Metric],
    constraints: list[dict[str, Any]],
) -> list[str] | None:
    predicates: list[str] = []
    seen: set[str] = set()

    def add(pred: str) -> None:
        key = " ".join(pred.split()).casefold()
        if key not in seen:
            seen.add(key)
            predicates.append(pred)

    for metric in metrics:
        for raw in metric.filters:
            match = _SIMPLE_FILTER_RE.match(str(raw))
            if not match:
                return None
            col, op, val = match.groups()
            add(f"{metric.table}.{col} {op} {_format_filter_literal(val)}")

    for c in constraints:
        kind = c.get("kind")
        if kind == "time":
            table = str(c.get("table") or layer.time_table)
            column = str(c.get("column") or layer.time_column)
            start = c.get("start")
            end = c.get("end")
            if not start or not end:
                return None
            add(f"{table}.{column} >= {_quote_literal(start)}")
            add(f"{table}.{column} < {_quote_literal(end)}")
        elif kind in {"categorical", "entity"}:
            table = str(c.get("table") or "")
            column = str(c.get("column") or "")
            value = c.get("value")
            if not table or not column or value is None:
                return None
            add(f"{table}.{column} = {_quote_literal(value)}")
        elif kind == "metric_filter":
            table = str(c.get("table") or "")
            column = str(c.get("column") or "")
            op = str(c.get("operator") or "")
            value = c.get("value")
            if not table or not column or op not in {">=", "<=", "!=", "<>", "=", ">", "<"}:
                return None
            if value is None:
                return None
            lit = _format_filter_literal(value)
            add(f"{table}.{column} {op} {lit}")
        elif kind in {"breakdown", "time_breakdown", "superlative"}:
            continue
        else:
            return None
    return predicates


def _bucket_expression(table: str, column: str, grain: str) -> str:
    target = f"{table}.{column}"
    if grain == "hour":
        return f"EXTRACT(hour FROM {target})"
    if grain == "day":
        return f"CAST({target} AS DATE)"
    return f"date_trunc('{grain}', {target})"


def _build_distinct_dimension_sql(
    layer: SemanticLayer,
    metrics: list[Metric],
    constraints: list[dict[str, Any]],
    question: str,
) -> str | None:
    if len(metrics) != 1:
        return None
    if " ".join(metrics[0].expression.split()).casefold() != "count(*)":
        return None
    if any(
        c.get("kind") in {"breakdown", "time_breakdown", "superlative"}
        for c in constraints
    ):
        return None
    dim = distinct_dimension_for_question(question, layer)
    if dim is None:
        return None
    base = metrics[0].table
    needed = {base, dim.table}
    for constraint in constraints:
        ctable = str(constraint.get("table") or "")
        if ctable:
            needed.add(ctable)
    graph = _join_graph(layer)
    joined = {base}
    join_clauses: list[str] = []
    for target in sorted(needed - {base}):
        path = _join_path(graph, base, target)
        if path is None:
            return None
        for frm, to, join in path:
            if to in joined:
                continue
            if frm not in joined:
                return None
            join_clauses.append(f"JOIN {to} ON {join.left} = {join.right}")
            joined.add(to)
    if not needed.issubset(joined):
        return None
    needed = needed | joined
    predicates = _build_request_predicates(layer, metrics, constraints)
    if predicates is None:
        return None
    sql = f"SELECT COUNT(DISTINCT {dim.table}.{dim.column}) AS n FROM {base}"
    if join_clauses:
        sql += " " + " ".join(join_clauses)
    if predicates:
        sql += " WHERE " + " AND ".join(predicates)
    table_cols = layer.table_columns()
    res = validate_sql(sql, layer.table_names(), settings.max_rows, table_cols)
    if not res.ok:
        return None
    errors = check_conformance(
        sql,
        constraints,
        {},
        table_cols,
        needed_tables=needed,
    )
    if errors:
        return None
    return sql


def _build_row_count_sql(
    layer: SemanticLayer,
    request: dict[str, Any],
    constraints: list[dict[str, Any]],
    question: str,
) -> str | None:
    table = row_count_table_for_question(question, layer)
    if not table:
        return None
    if request.get("dimensions"):
        return None
    if any(
        c.get("kind") in {"breakdown", "time_breakdown", "superlative"}
        for c in constraints
    ):
        return None
    needed = {table}
    for constraint in constraints:
        ctable = str(constraint.get("table") or "")
        if ctable:
            needed.add(ctable)
    graph = _join_graph(layer)
    joined = {table}
    join_clauses: list[str] = []
    for target in sorted(needed - {table}):
        path = _join_path(graph, table, target)
        if path is None:
            return None
        for frm, to, join in path:
            if to in joined:
                continue
            if frm not in joined:
                return None
            join_clauses.append(f"JOIN {to} ON {join.left} = {join.right}")
            joined.add(to)
    if not needed.issubset(joined):
        return None
    needed = needed | joined
    predicates = _build_request_predicates(layer, [], constraints)
    if predicates is None:
        return None
    sql = f"SELECT COUNT(*) AS n FROM {table}"
    if join_clauses:
        sql += " " + " ".join(join_clauses)
    if predicates:
        sql += " WHERE " + " AND ".join(predicates)
    table_cols = layer.table_columns()
    res = validate_sql(sql, layer.table_names(), settings.max_rows, table_cols)
    if not res.ok:
        return None
    errors = check_conformance(
        sql,
        constraints,
        {},
        table_cols,
        needed_tables=needed,
    )
    if errors:
        return None
    return sql



def _build_period_comparison_sql(
    layer: SemanticLayer,
    metrics: list[Metric],
    constraints: list[dict[str, Any]],
    request: dict[str, Any],
    question: str,
) -> str | None:
    """Build a two-window period comparison from resolved constraints.

    Windows come exclusively from the existing constraint resolver. The query
    computes absolute and percent change from a single aggregate query; the
    scalar form returns ``pct_change`` to match the existing percentage-change
    contract, while the breakdown form exposes both change columns.
    """
    if len(metrics) != 1 or not _simple_metric(metrics[0]):
        return None
    if any(
        c.get("kind") in {"time_breakdown", "superlative"}
        for c in constraints
    ):
        return None
    time_constraints = [c for c in constraints if c.get("kind") == "time"]
    if len(time_constraints) != 2:
        return None
    breakdowns = [c for c in constraints if c.get("kind") == "breakdown"]
    if len(breakdowns) > 1:
        return None
    if any(c.get("kind") not in {
        "time", "categorical", "entity", "metric_filter", "breakdown"
    } for c in constraints):
        return None
    for window in time_constraints:
        if not window.get("start") or not window.get("end"):
            return None

    metric = metrics[0]
    allowed_filters: set[tuple[str, str, str, str]] = set()
    for raw in metric.filters:
        match = _SIMPLE_FILTER_RE.match(str(raw))
        if not match:
            return None
        column, operator, value = match.groups()
        allowed_filters.add(
            (
                metric.table.lower(),
                column.lower(),
                operator,
                value.strip().strip("'\""),
            )
        )
    filtered_constraints = [
        c
        for c in constraints
        if c.get("kind") != "metric_filter"
        or (
            str(c.get("table") or "").lower(),
            str(c.get("column") or "").lower(),
            str(c.get("operator") or ""),
            str(c.get("value") or "").strip().strip("'\""),
        )
        in allowed_filters
    ]

    base = metric.table
    needed: set[str] = {base} | {
        str(c.get("table")) for c in filtered_constraints if c.get("table")
    }
    graph = _join_graph(layer)
    joined = {base}
    join_clauses: list[str] = []
    for target in sorted(needed - {base}):
        path = _join_path(graph, base, target)
        if path is None:
            return None
        for frm, to, join in path:
            if to in joined:
                continue
            if frm not in joined:
                return None
            join_clauses.append(f"JOIN {to} ON {join.left} = {join.right}")
            joined.add(to)
    if not needed.issubset(joined):
        return None
    needed = needed | joined

    predicate_constraints = [
        c for c in filtered_constraints if c.get("kind") != "time"
    ]
    predicates = _build_request_predicates(layer, metrics, predicate_constraints)
    if predicates is None:
        return None
    where_sql = " WHERE " + " AND ".join(predicates) if predicates else ""

    current, previous = time_constraints[0], time_constraints[1]

    def window_condition(window: dict[str, Any]) -> str:
        table = str(window.get("table") or layer.time_table)
        column = str(window.get("column") or layer.time_column)
        start = _quote_literal(window["start"])
        end = _quote_literal(window["end"])
        return f"{table}.{column} >= {start} AND {table}.{column} < {end}"

    current_filter = window_condition(current)
    previous_filter = window_condition(previous)
    current_expr = f"{metric.expression} FILTER (WHERE {current_filter})"
    previous_expr = f"{metric.expression} FILTER (WHERE {previous_filter})"

    from_sql = f"FROM {base}"
    if join_clauses:
        from_sql += " " + " ".join(join_clauses)

    if breakdowns:
        dim = breakdowns[0]
        table = str(dim.get("table") or "")
        column = str(dim.get("column") or "")
        if not table or not column:
            return None
        alias = column
        abs_expr = f"({current_expr}) - ({previous_expr})"
        pct_expr = (
            "CASE WHEN "
            f"({previous_expr}) IS NULL OR ({previous_expr}) = 0 THEN NULL "
            f"ELSE ({abs_expr}) * 100.0 / ({previous_expr}) END"
        )
        sql = (
            f"SELECT {table}.{column} AS {alias},"
            f" {current_expr} AS current_value,"
            f" {previous_expr} AS previous_value,"
            f" {abs_expr} AS abs_change,"
            f" {pct_expr} AS pct_change"
            f" {from_sql}{where_sql}"
            f" GROUP BY {table}.{column}"
            f" ORDER BY ABS({abs_expr}) DESC, {table}.{column} ASC"
        )
    else:
        sql = (
            "WITH period_windows AS ("
            f" SELECT {current_expr} AS current_value,"
            f" {previous_expr} AS previous_value"
            f" {from_sql}{where_sql}"
            "), period_changes AS ("
            " SELECT current_value, previous_value,"
            " current_value - previous_value AS abs_change,"
            " CASE WHEN previous_value IS NULL OR previous_value = 0"
            " THEN NULL ELSE (current_value - previous_value) * 100.0"
            " / previous_value END AS pct_change"
            " FROM period_windows"
            ")"
            " SELECT pct_change FROM period_changes"
        )

    table_cols = layer.table_columns()
    result = validate_sql(sql, layer.table_names(), settings.max_rows, table_cols)
    if not result.ok:
        return None
    errors = check_conformance(
        sql,
        constraints,
        {},
        table_cols,
        needed_tables=needed,
    )
    if errors:
        return None
    return sql

def build_sql(
    layer: SemanticLayer,
    request: dict[str, Any],
    constraints: list[dict[str, Any]] | None = None,
    *,
    question: str | None = None,
    followup: bool = False,
) -> str | None:
    """Build a simple aggregate query from the semantic layer, or return None."""
    constraints = list(constraints or [])
    request_metrics = [str(m) for m in (request.get("metrics") or [])]
    q = question if question is not None else str(request.get("question") or "")
    if not request_metrics:
        return _build_row_count_sql(layer, request, constraints, q)
    metrics: list[Metric] = []
    for name in request_metrics:
        metric = layer.metric(name)
        if metric is None:
            return None
        metrics.append(metric)
    if q and metrics:
        grounded = [metric for metric in metrics if _metric_mentioned(metric, q)]
        if grounded:
            metrics = grounded
    if len(metrics) > 2 or any(not _simple_metric(metric) for metric in metrics):
        return None
    metric_names = [metric.name for metric in metrics]
    if settings.period_template_enabled:
        period_sql = _build_period_comparison_sql(
            layer, metrics, constraints, request, q
        )
        if period_sql is not None:
            return period_sql
    allowed_filters: set[tuple[str, str, str, str]] = set()
    for metric in metrics:
        for raw in metric.filters:
            match = _SIMPLE_FILTER_RE.match(str(raw))
            if not match:
                return None
            column, operator, value = match.groups()
            allowed_filters.add(
                (
                    metric.table.lower(),
                    column.lower(),
                    operator,
                    value.strip().strip("'\""),
                )
            )
    constraints = [
        c
        for c in constraints
        if c.get("kind") != "metric_filter"
        or (
            str(c.get("table") or "").lower(),
            str(c.get("column") or "").lower(),
            str(c.get("operator") or ""),
            str(c.get("value") or "").strip().strip("'\""),
        )
        in allowed_filters
    ]

    breakdowns = [c for c in constraints if c.get("kind") == "breakdown"]
    time_breakdowns = [c for c in constraints if c.get("kind") == "time_breakdown"]
    if len(breakdowns) + len(time_breakdowns) > 1:
        return None
    if len(breakdowns) > 1 or len(time_breakdowns) > 1:
        return None

    is_why_question = bool(
        re.search(
            r"\b(?:why|what\s+(?:drove|caused)|reason\s+for|explain\s+(?:the|why))\b",
            q,
            re.IGNORECASE,
        )
    )
    if q and not is_why_question and _UNSUPPORTED_QUESTION_RE.search(q):
        return None
    time_constraints = [c for c in constraints if c.get("kind") == "time"]
    if len(time_constraints) > 1:
        return None
    constraint_cols = {
        (str(c.get("table") or "").lower(), str(c.get("column") or "").lower())
        for c in constraints
        if c.get("kind") in {"categorical", "entity", "time", "metric_filter"}
    }
    for key, val in (request.get("filters") or {}).items():
        if val is None or val == "":
            continue
        dim = find_dimension_for_key(layer, str(key))
        if dim is None:
            return None
        if dim.column.lower() in {layer.time_column.lower(), "date"}:
            if not time_constraints:
                return None
            continue
        if (dim.table.lower(), dim.column.lower()) not in constraint_cols:
            return None
    superlative = next((c for c in constraints if c.get("kind") == "superlative"), None)
    distinct_sql = _build_distinct_dimension_sql(layer, metrics, constraints, q)
    if distinct_sql is not None:
        return distinct_sql

    needed: set[str] = {m.table for m in metrics}
    for c in constraints:
        if c.get("kind") in {
            "time", "categorical", "entity", "metric_filter", "breakdown", "time_breakdown"
        }:
            table = str(c.get("table") or "")
            if table:
                needed.add(table)
    if not needed:
        return None

    base = metrics[0].table
    graph = _join_graph(layer)
    joined = {base}
    join_clauses: list[str] = []
    for target in sorted(needed - {base}):
        path = _join_path(graph, base, target)
        if path is None:
            return None
        for frm, to, join in path:
            if to in joined:
                continue
            if frm not in joined:
                return None
            if (
                any(
                    m.expression.strip().casefold().startswith("count(")
                    and m.table == base
                    for m in metrics
                )
                and join.right.split(".", 1)[0] == base
                and join.type == "many_to_one"
            ):
                return None
            join_clauses.append(f"JOIN {to} ON {join.left} = {join.right}")
            joined.add(to)
    if not needed.issubset(joined):
        return None
    needed = needed | joined

    predicates = _build_request_predicates(layer, metrics, constraints)
    if predicates is None:
        return None

    select_parts: list[str] = []
    dim_alias: str | None = None
    time_alias: str | None = None

    if breakdowns:
        c = breakdowns[0]
        table = str(c.get("table") or "")
        column = str(c.get("column") or "")
        if not table or not column:
            return None
        dim_alias = column
        select_parts.append(f"{table}.{column} AS {column}")
    elif time_breakdowns:
        c = time_breakdowns[0]
        table = str(c.get("table") or layer.time_table)
        column = str(c.get("column") or layer.time_column)
        grain = str(c.get("grain") or "").lower()
        if grain not in {"month", "week", "year", "quarter", "day", "hour"}:
            return None
        time_alias = grain
        select_parts.append(f"{_bucket_expression(table, column, grain)} AS {grain}")

    metric_aliases: list[str] = []
    for metric in metrics:
        metric_aliases.append(metric.name)
        select_parts.append(f"{metric.expression} AS {metric.name}")

    if not select_parts:
        return None

    sql = f"SELECT {', '.join(select_parts)} FROM {base}"
    if join_clauses:
        sql += " " + " ".join(join_clauses)
    if predicates:
        sql += " WHERE " + " AND ".join(predicates)

    if dim_alias is not None or time_alias is not None:
        sql += " GROUP BY 1"

    if superlative is not None and dim_alias is None and time_alias is None:
        # A scalar aggregate returns exactly one row; ORDER BY/LIMIT is meaningless.
        superlative = None
    direction = "ASC" if _ASCENDING_RE.search(q) else "DESC"
    limit = int(superlative.get("limit") or 1) if superlative is not None else None
    if time_alias is not None:
        metric_alias = metric_aliases[0]
        if superlative is not None:
            sql += f" ORDER BY {metric_alias} {direction}, {time_alias} ASC"
        else:
            sql += f" ORDER BY {time_alias} ASC"
    elif dim_alias is not None:
        metric_alias = metric_aliases[0]
        if _ALPHABETICAL_RE.search(q):
            sql += f" ORDER BY {dim_alias} ASC"
        else:
            sql += f" ORDER BY {metric_alias} {direction}, {dim_alias} ASC"
    elif superlative is not None:
        sql += f" ORDER BY {metric_aliases[0]} {direction}"

    if limit is not None:
        sql += f" LIMIT {limit}"

    table_cols = layer.table_columns()
    res = validate_sql(sql, layer.table_names(), settings.max_rows, table_cols)
    if not res.ok:
        return None
    errors = check_conformance(
        sql,
        constraints,
        {},
        table_cols,
        needed_tables=needed,
        time_columns=(
            {(layer.time_table.lower(), layer.time_column.lower())} if followup else None
        ),
        question=q,
        requested_metrics=metric_names,
        metric_definitions={m.name: m.expression for m in layer.metrics},
        required_expressions={
            m.name: m.expression for m in layer.metrics if m.requires_expression
        },
    )
    if errors:
        return None
    return sql
