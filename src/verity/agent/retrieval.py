"""Schema retrieval: pick the relevant slice of a large semantic layer."""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from verity.semantic.schema import Column, Dimension, Join, Metric, SemanticLayer, Table

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "about", "above", "across", "after", "all", "also", "an", "and", "any", "are",
    "around", "as", "at", "be", "been", "before", "below", "between", "both", "but", "by",
    "can", "could", "data", "did", "do", "does", "each", "for", "from", "give", "had", "has",
    "have", "how", "in", "information", "into", "is", "it", "its", "list", "many", "me",
    "more", "most", "much", "of", "on", "only", "or", "other", "over", "per", "please",
    "record", "records", "row", "rows", "show", "some", "table", "tables", "tell", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "to",
    "total", "under", "value", "values", "was", "were", "what", "when", "where", "which",
    "who", "why", "with", "would",
}


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in _WORD_RE.findall((text or "").casefold())
        if len(token) >= 2 and token not in _STOPWORDS
    }


def _normalized(text: str) -> str:
    return " ".join(_WORD_RE.findall((text or "").casefold()))


def _phrase_in(phrase: str, normalized_text: str) -> bool:
    needle = _normalized(phrase)
    return bool(needle) and f" {needle} " in f" {normalized_text} "


@dataclass(frozen=True)
class SchemaSlice:
    tables: tuple[Table, ...]
    columns: dict[str, tuple[Column, ...]] = field(default_factory=dict)
    joins: tuple[Join, ...] = field(default_factory=tuple)
    metrics: tuple[Metric, ...] = field(default_factory=tuple)
    dimensions: tuple[Dimension, ...] = field(default_factory=tuple)
    full: bool = False

    def to_prompt_context(self, layer: SemanticLayer) -> str:
        if self.full:
            return layer.to_prompt_context()
        lines = [f"Dataset: {layer.name}. {layer.description}"]
        for table in self.tables:
            cols = ", ".join(c.name for c in self.columns.get(table.name, ()) if not c.pii)
            lines.append(f"TABLE {table.name}: {table.description} | columns: {cols}")
        for join in self.joins:
            lines.append(f"JOIN {join.left} -> {join.right} ({join.type})")
        for metric in self.metrics:
            filters = f" WHERE {' AND '.join(metric.filters)}" if metric.filters else ""
            lines.append(
                f"METRIC {metric.name} = {metric.expression} on {metric.table}"
                f"{filters}  -- {metric.description}"
            )
        for dimension in self.dimensions:
            lines.append(f"DIMENSION {dimension.name} = {dimension.table}.{dimension.column}")
        return "\n".join(lines)


def _full_slice(layer: SemanticLayer) -> SchemaSlice:
    return SchemaSlice(
        tables=tuple(layer.tables),
        columns={t.name: tuple(c for c in t.columns if not c.pii) for t in layer.tables},
        joins=tuple(layer.joins),
        metrics=tuple(layer.metrics),
        dimensions=tuple(layer.dimensions),
        full=True,
    )


def _explicit_names(parsed: dict[str, Any], key: str) -> set[str]:
    raw = parsed.get(key) or []
    return {str(name).casefold() for name in raw if name}


def _request_text(
    question: str,
    parsed: dict[str, Any] | None,
    resolved_entities: dict[str, Any] | None,
    constraints: list[dict[str, Any]] | None,
) -> str:
    parts = [question or ""]
    parsed = parsed or {}
    for key in ("metrics", "dimensions"):
        parts.extend(str(v) for v in (parsed.get(key) or []))
    for value in parsed.values():
        if isinstance(value, (str, int, float)):
            parts.append(str(value))
        elif isinstance(value, list):
            parts.extend(str(item) for item in value if isinstance(item, (str, int, float)))
    if resolved_entities:
        for key, value in resolved_entities.items():
            parts.append(str(key))
            if isinstance(value, (str, int, float)):
                parts.append(str(value))
            elif isinstance(value, dict):
                parts.extend(str(v) for v in value.values() if isinstance(v, (str, int, float)))
    for constraint in constraints or []:
        if isinstance(constraint, dict):
            parts.extend(str(v) for v in constraint.values() if isinstance(v, (str, int, float)))
    return "\n".join(parts)


def _score_entry(
    name: str,
    synonyms: list[str],
    description: str,
    tokens: set[str],
    normalized_text: str,
    explicit: set[str],
) -> int:
    score = 0
    if name.casefold() in explicit or _phrase_in(name, normalized_text):
        score += 6
    for synonym in synonyms:
        if _phrase_in(synonym, normalized_text):
            score += 3
    score += min(len(tokens & _tokens(description)), 4)
    return score


def _find_join_path(
    start: str,
    goal: str,
    adjacency: dict[str, list[tuple[str, Join]]],
) -> tuple[list[str], list[Join]] | None:
    if start == goal:
        return [start], []
    parent: dict[str, tuple[str, Join] | None] = {start: None}
    queue: deque[str] = deque([start])
    while queue:
        current = queue.popleft()
        for neighbor, join in adjacency.get(current, []):
            if neighbor in parent:
                continue
            parent[neighbor] = (current, join)
            if neighbor == goal:
                nodes = [goal]
                joins: list[Join] = []
                node = goal
                while parent[node] is not None:
                    prev, edge = parent[node]  # type: ignore[misc]
                    joins.append(edge)
                    nodes.append(prev)
                    node = prev
                return list(reversed(nodes)), list(reversed(joins))
            queue.append(neighbor)
    return None


def retrieve_schema_slice(
    layer: SemanticLayer,
    question: str,
    parsed: dict[str, Any] | None = None,
    resolved_entities: dict[str, Any] | None = None,
    constraints: list[dict[str, Any]] | None = None,
    *,
    extra_text: str = "",
    min_tables: int = 6,
) -> SchemaSlice:
    """Return full layer context for small layers, otherwise a relevant slice."""
    if len(layer.tables) <= min_tables:
        return _full_slice(layer)

    parsed = parsed or {}
    text = _request_text(question, parsed, resolved_entities, constraints)
    if extra_text:
        text = f"{text}\n{extra_text}"
    normalized_text = _normalized(text)
    tokens = _tokens(text)
    explicit_metrics = _explicit_names(parsed, "metrics")
    explicit_dimensions = _explicit_names(parsed, "dimensions")

    table_scores: dict[str, int] = {table.name: 0 for table in layer.tables}
    table_by_name = {table.name: table for table in layer.tables}

    for table in layer.tables:
        if _phrase_in(table.name, normalized_text):
            table_scores[table.name] += 5
        score = table_scores[table.name] + min(len(tokens & _tokens(table.description)), 4)
        for column in table.columns:
            if column.pii:
                continue
            if _phrase_in(column.name, normalized_text):
                score += 2
        table_scores[table.name] = score

    selected_metrics: list[Metric] = []
    for metric in layer.metrics:
        score = _score_entry(
            metric.name,
            metric.synonyms,
            metric.description,
            tokens,
            normalized_text,
            explicit_metrics,
        )
        if metric.table in table_scores:
            table_scores[metric.table] += score
        if score > 0 or metric.name.casefold() in explicit_metrics:
            selected_metrics.append(metric)

    selected_dimensions: list[Dimension] = []
    for dimension in layer.dimensions:
        score = _score_entry(
            dimension.name,
            dimension.synonyms,
            dimension.description,
            tokens,
            normalized_text,
            explicit_dimensions,
        )
        if dimension.table in table_scores:
            table_scores[dimension.table] += score
        if score > 0 or dimension.name.casefold() in explicit_dimensions:
            selected_dimensions.append(dimension)

    selected = {name for name, score in table_scores.items() if score > 0}
    selected.update(metric.table for metric in selected_metrics)
    selected.update(dimension.table for dimension in selected_dimensions)
    if not selected:
        selected.add(layer.time_table)

    adjacency: dict[str, list[tuple[str, Join]]] = {table.name: [] for table in layer.tables}
    for join in layer.joins:
        left_table = join.left.split(".", 1)[0]
        right_table = join.right.split(".", 1)[0]
        if left_table in table_by_name and right_table in table_by_name:
            adjacency[left_table].append((right_table, join))
            adjacency[right_table].append((left_table, join))

    path_joins: list[Join] = []
    base_selected = sorted(selected)
    for index, left in enumerate(base_selected):
        for right in base_selected[index + 1 :]:
            path = _find_join_path(left, right, adjacency)
            if path is None:
                continue
            path_nodes, path_edges = path
            selected.update(path_nodes)
            for edge in path_edges:
                if edge not in path_joins:
                    path_joins.append(edge)

    joins = [
        join
        for join in layer.joins
        if join.left.split(".", 1)[0] in selected
        and join.right.split(".", 1)[0] in selected
    ]
    if not path_joins and joins:
        path_joins = joins

    tables = tuple(table for table in layer.tables if table.name in selected)
    columns = {table.name: tuple(c for c in table.columns if not c.pii) for table in tables}
    metrics = tuple(metric for metric in layer.metrics if metric.table in selected)
    dimensions = tuple(dimension for dimension in layer.dimensions if dimension.table in selected)
    return SchemaSlice(
        tables=tables,
        columns=columns,
        joins=tuple(joins),
        metrics=metrics,
        dimensions=dimensions,
        full=False,
    )


def retrieve_schema_context(
    layer: SemanticLayer,
    question: str,
    parsed: dict[str, Any] | None = None,
    resolved_entities: dict[str, Any] | None = None,
    constraints: list[dict[str, Any]] | None = None,
    *,
    extra_text: str = "",
    min_tables: int = 6,
) -> str:
    slice_ = retrieve_schema_slice(
        layer,
        question,
        parsed,
        resolved_entities,
        constraints,
        extra_text=extra_text,
        min_tables=min_tables,
    )
    return slice_.to_prompt_context(layer)
