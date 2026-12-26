"""Semantic layer schema.

The semantic layer is DATA (a YAML file), not code. Nothing dataset-specific may live
anywhere else in the codebase. This is what makes the agent reusable across datasets.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class Column(BaseModel):
    name: str
    description: str = ""
    pii: bool = False
    synonyms: list[str] = Field(default_factory=list)


class Table(BaseModel):
    name: str
    description: str = ""
    synonyms: list[str] = Field(default_factory=list)
    columns: list[Column] = Field(default_factory=list)


class Join(BaseModel):
    left: str   # "trips.start_station_id"
    right: str  # "stations.station_id"
    type: str = "many_to_one"


class Metric(BaseModel):
    name: str
    label: str = ""
    description: str
    table: str                       # base table the expression is evaluated on
    expression: str                  # SQL aggregate, e.g. "COUNT(*)"
    filters: list[str] = Field(default_factory=list)  # SQL predicates always applied
    unit: str = ""
    higher_is_better: bool | None = None
    additive: bool = False           # can breakdown sums be reconciled with a prior total?
    requires_expression: bool = False  # conformance must verify this exact expression
    synonyms: list[str] = Field(default_factory=list)


class Dimension(BaseModel):
    name: str
    label: str = ""
    table: str
    column: str
    description: str = ""
    synonyms: list[str] = Field(default_factory=list)
    resolvable: bool = False         # build an entity-resolution index for its values?
    role: Literal["start", "end"] | None = None
    join_on: str | None = None       # e.g. "trips.end_station_id = stations.station_id"
    aliases: dict[str, str] = Field(default_factory=dict)
    value_pattern: str | None = None
    priority: int = 0


class _TableColumnMap(dict[str, set[str]]):
    """Allowed non-PII columns with PII metadata attached for the validator."""

    def __init__(
        self,
        data: dict[str, set[str]],
        pii_columns: dict[str, set[str]],
    ) -> None:
        super().__init__(data)
        self.pii_columns = pii_columns


class DecompositionHint(BaseModel):
    kind: Literal["price_volume_mix", "volume_basket", "fx"]
    dimension: str | None = None
    price_column: str | None = None
    revenue_column: str | None = None
    volume_column: str | None = None
    local_column: str | None = None
    fx_column: str | None = None


class DashboardHints(BaseModel):
    headline_metrics: list[str] = Field(default_factory=list)
    default_dimensions: list[str] = Field(default_factory=list)
    driver_dimensions: list[str] = Field(default_factory=list)
    dimension_hierarchies: list[list[str]] = Field(default_factory=list)
    decompositions: dict[str, list[DecompositionHint]] = Field(default_factory=dict)

    @field_validator("decompositions", mode="before")
    @classmethod
    def _normalize_decompositions(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        normalized: dict[str, Any] = {}
        for metric_name, raw in value.items():
            if raw is None:
                normalized[metric_name] = []
            elif isinstance(raw, list):
                normalized[metric_name] = raw
            else:
                normalized[metric_name] = [raw]
        return normalized


class SemanticLayer(BaseModel):
    name: str
    description: str = ""
    pii_refusal: str | None = None
    time_table: str
    time_column: str
    tables: list[Table]
    joins: list[Join] = Field(default_factory=list)
    metrics: list[Metric]
    dimensions: list[Dimension] = Field(default_factory=list)
    sql_guidance: list[str] = Field(default_factory=list)
    example_questions: list[str] = Field(default_factory=list)
    meta_example_questions: list[str] = Field(default_factory=list)
    dashboard: DashboardHints = Field(default_factory=DashboardHints)

    @model_validator(mode="after")
    def _check_references(self) -> SemanticLayer:
        names = {t.name for t in self.tables}
        if self.time_table not in names:
            raise ValueError(f"time_table '{self.time_table}' not in tables")
        for m in self.metrics:
            if m.table not in names:
                raise ValueError(f"metric '{m.name}' references unknown table '{m.table}'")
        for d in self.dimensions:
            if d.table not in names:
                raise ValueError(f"dimension '{d.name}' references unknown table '{d.table}'")
        for j in self.joins:
            for side in (j.left, j.right):
                if side.split(".")[0] not in names:
                    raise ValueError(f"join references unknown table in '{side}'")
        metric_names = [m.name for m in self.metrics]
        if len(metric_names) != len(set(metric_names)):
            raise ValueError("duplicate metric names")
        metric_set = set(metric_names)
        dimension_set = {d.name for d in self.dimensions}
        for name in self.dashboard.headline_metrics:
            if name not in metric_set:
                raise ValueError(f"dashboard hint references unknown metric '{name}'")
        for name in self.dashboard.default_dimensions:
            if name not in dimension_set:
                raise ValueError(f"dashboard hint references unknown dimension '{name}'")
        for name in self.dashboard.driver_dimensions:
            if name not in dimension_set:
                raise ValueError(f"dashboard driver hint references unknown dimension '{name}'")
        for hierarchy in self.dashboard.dimension_hierarchies:
            for name in hierarchy:
                if name not in dimension_set:
                    raise ValueError(
                        f"dashboard hierarchy references unknown dimension '{name}'"
                    )
        for metric_name, hints in self.dashboard.decompositions.items():
            if metric_name not in metric_set:
                raise ValueError(
                    f"dashboard decomposition references unknown metric '{metric_name}'"
                )
            for hint in hints:
                if hint.kind == "price_volume_mix" and not (
                    (hint.price_column or hint.revenue_column) and hint.volume_column
                ):
                    raise ValueError(
                        f"price_volume_mix hint for '{metric_name}' needs price_column and volume_column"
                    )
                if hint.kind == "volume_basket" and not (
                    (hint.revenue_column or hint.price_column) and hint.volume_column
                ):
                    raise ValueError(
                        f"volume_basket hint for '{metric_name}' needs revenue_column and volume_column"
                    )
                if hint.kind == "fx" and not (hint.local_column and hint.fx_column):
                    raise ValueError(
                        f"fx hint for '{metric_name}' needs local_column and fx_column"
                    )
                if hint.dimension and hint.dimension not in dimension_set:
                    raise ValueError(
                        f"dashboard decomposition references unknown dimension '{hint.dimension}'"
                    )
        return self

    def table_names(self) -> set[str]:
        return {t.name.lower() for t in self.tables}

    def table_columns(self) -> dict[str, set[str]]:
        return _TableColumnMap(
            {
                t.name.lower(): {c.name.lower() for c in t.columns if not c.pii}
                for t in self.tables
            },
            self.pii_columns(),
        )

    def pii_columns(self) -> dict[str, set[str]]:
        return {
            t.name.lower(): {c.name.lower() for c in t.columns if c.pii}
            for t in self.tables
            if any(c.pii for c in t.columns)
        }

    def metric(self, name: str) -> Metric | None:
        return next((m for m in self.metrics if m.name == name), None)

    def to_plain_schema_context(self) -> str:
        """Plain schema only (tables, columns, joins) without metric definitions."""
        lines = [f"Dataset: {self.name}. {self.description}"]
        for t in self.tables:
            cols = ", ".join(c.name for c in t.columns if not c.pii)
            lines.append(f"TABLE {t.name}: {t.description} | columns: {cols}")
        for j in self.joins:
            lines.append(f"JOIN {j.left} -> {j.right} ({j.type})")
        return "\n".join(lines)

    def to_prompt_context(self) -> str:
        """Compact text description for LLM prompts. Contains definitions only, never data."""
        lines = [f"Dataset: {self.name}. {self.description}"]
        for t in self.tables:
            cols = ", ".join(c.name for c in t.columns if not c.pii)
            lines.append(f"TABLE {t.name}: {t.description} | columns: {cols}")
        for j in self.joins:
            lines.append(f"JOIN {j.left} -> {j.right} ({j.type})")
        for m in self.metrics:
            f = f" WHERE {' AND '.join(m.filters)}" if m.filters else ""
            lines.append(f"METRIC {m.name} = {m.expression} on {m.table}{f}  -- {m.description}")
        for d in self.dimensions:
            lines.append(f"DIMENSION {d.name} = {d.table}.{d.column}")
        return "\n".join(lines)
