"""Declarative dashboard spec. The model emits JSON; this schema validates it; a fixed
frontend renders it. The model never writes frontend code or touches numbers."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

PanelType = Literal["kpi_row", "line", "bar", "waterfall", "histogram", "scatter", "table", "heatmap"]
MAX_PANELS = 5


class Panel(BaseModel):
    id: int
    type: PanelType
    title: str                      # states the takeaway, not the metric name
    metric: str | None = None       # must exist in the semantic layer (checked elsewhere)
    by: str | None = None
    sql: str = ""                   # the validated SQL: shown as a "receipt"


class Insight(BaseModel):
    text: str
    evidence_panel_ids: list[int] = Field(min_length=1)
    confidence: Literal["low", "medium", "high"]


class Recommendation(BaseModel):
    action: str
    impact: str
    caveat: str
    evidence_panel_ids: list[int] = Field(min_length=1)


class DashboardSpec(BaseModel):
    title: str
    headline: str
    panels: list[Panel] = Field(min_length=1, max_length=MAX_PANELS)
    insights: list[Insight] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)

    @model_validator(mode="after")
    def _evidence_exists(self) -> DashboardSpec:
        ids = {p.id for p in self.panels}
        for item in [*self.insights, *self.recommendations]:
            missing = set(item.evidence_panel_ids) - ids
            if missing:
                raise ValueError(f"evidence references unknown panel ids {sorted(missing)}")
        return self
