"""Declarative dashboard spec. Code emits JSON; this schema validates it; a fixed
frontend renders it. No model writes numbers, frontend code, or SQL."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

PanelType = Literal[
    "kpi_row",
    "line",
    "bar",
    "waterfall",
    "histogram",
    "scatter",
    "table",
]
MAX_PANELS = 5
PanelStatus = Literal["ok", "failed"]
Confidence = Literal["low", "medium", "high"]


class Panel(BaseModel):
    id: int
    type: PanelType
    title: str
    takeaway: str = ""
    metrics: list[str] = Field(default_factory=list)
    by: str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    display_rows: list[dict[str, Any]] = Field(default_factory=list)
    sql: str = ""
    executed_sql: str = ""
    status: PanelStatus = "ok"
    error: str | None = None
    # Kept for backwards compatibility with early dashboard code and tests.
    metric: str | None = None


class Insight(BaseModel):
    text: str
    evidence_panel_ids: list[int] = Field(min_length=1)
    confidence: Confidence


class Recommendation(BaseModel):
    action: str
    impact: str
    caveat: str
    evidence_panel_ids: list[int] = Field(min_length=1)


class DashboardSpec(BaseModel):
    title: str
    headline: str
    panels: list[Panel] = Field(min_length=1, max_length=MAX_PANELS)
    confidence: Confidence = "medium"
    confidence_reasons: list[str] = Field(default_factory=list)
    facts: list[dict[str, Any]] = Field(default_factory=list)
    filters: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    insights: list[Insight] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)

    @model_validator(mode="after")
    def _integrity(self) -> DashboardSpec:
        panel_ids = [p.id for p in self.panels]
        if len(panel_ids) != len(set(panel_ids)):
            raise ValueError("panel ids must be unique")
        ids = set(panel_ids)
        for item in [*self.insights, *self.recommendations]:
            missing = set(item.evidence_panel_ids) - ids
            if missing:
                raise ValueError(f"evidence references unknown panel ids {sorted(missing)}")
        return self


def validate_spec_metrics(spec: DashboardSpec, layer: Any) -> None:
    """Ensure every panel metric/dimension is declared in the semantic layer."""
    metric_names = {m.name for m in layer.metrics}
    dimension_names = {d.name for d in layer.dimensions}
    for panel in spec.panels:
        for metric in panel.metrics:
            if metric not in metric_names:
                raise ValueError(
                    f"panel {panel.id} references unknown metric {metric!r}"
                )
        if panel.metric and panel.metric not in metric_names:
            raise ValueError(
                f"panel {panel.id} references unknown metric {panel.metric!r}"
            )
        if panel.by and panel.by not in dimension_names and panel.by not in {
            "hour",
            "day",
            "week",
            "month",
            "quarter",
            "year",
        }:
            raise ValueError(
                f"panel {panel.id} references unknown dimension {panel.by!r}"
            )
