"""Typed Pydantic response contract (v1) for Verity HTTP endpoints."""
from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from verity.dashboard.spec import (
    MAX_PANELS,
    ChartComparison,
    ChartKind,
    ChartSpec,
    Confidence,
    DashboardSpec,
    Panel,
    PanelStatus,
    PanelType,
    PanelVariant,
)

CONTRACT_VERSION: Literal["1"] = "1"
ResponseStatus = Literal["answer", "needs_input", "refused", "error", "dashboard"]

__all__ = [
    "CONTRACT_VERSION",
    "MAX_PANELS",
    "AnalysisPayload",
    "AnswerResponse",
    "ApiResponse",
    "AskRequest",
    "Capabilities",
    "ChartComparison",
    "ChartKind",
    "ChartSpec",
    "Confidence",
    "DashboardResponse",
    "DashboardSpec",
    "ErrorResponse",
    "FactItem",
    "HealthResponse",
    "MetaDimension",
    "MetaMetric",
    "MetaResponse",
    "NeedsInputResponse",
    "Panel",
    "PanelStatus",
    "PanelType",
    "PanelVariant",
    "Receipts",
    "RefusedResponse",
    "ResponseStatus",
    "ResumeRequest",
    "Timings",
]


class AskRequest(BaseModel):
    question: str
    thread_id: str | None = None


class ResumeRequest(BaseModel):
    thread_id: str
    answer: str


class Timings(BaseModel):
    model_config = ConfigDict(extra="allow")

    total_ms: int
    llm_ms: int


class FactItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    label: str
    value: Any = None
    unit: str = ""
    direction: Literal["up", "down", "flat"] = "flat"
    evidence: dict[str, Any] = Field(default_factory=dict)


class AnalysisPayload(BaseModel):
    model_config = ConfigDict(extra="allow")

    facts: list[FactItem] = Field(default_factory=list)
    charts: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)


class Receipts(BaseModel):
    model_config = ConfigDict(extra="allow")

    sql: str | None = None
    executed_sql: str | None = None
    row_cap: int | None = None
    repairs: list[Any] = Field(default_factory=list)


class _ContractBase(BaseModel):
    model_config = ConfigDict(extra="allow")

    contract_version: Literal["1"] = CONTRACT_VERSION
    notes: list[str] = Field(default_factory=list)


class AnswerResponse(_ContractBase):
    status: Literal["answer"] = "answer"
    answer: str = ""
    summary: str | None = None
    sql: str | None = None
    executed_sql: str | None = None
    row_cap: int | None = None
    repairs: list[Any] = Field(default_factory=list)
    sql_path: str | None = None
    rows: list[dict[str, Any]] = Field(default_factory=list)
    display_rows: list[dict[str, Any]] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    facts: list[FactItem] = Field(default_factory=list)
    analysis: AnalysisPayload = Field(default_factory=AnalysisPayload)
    thread_id: str | None = None
    timings: Timings | None = None
    receipts: Receipts = Field(default_factory=Receipts)


class NeedsInputResponse(_ContractBase):
    status: Literal["needs_input"] = "needs_input"
    question: str
    options: list[str] = Field(default_factory=list)
    kind: str = "clarify"
    thread_id: str | None = None


class RefusedResponse(_ContractBase):
    status: Literal["refused"] = "refused"
    reason: str


class ErrorResponse(_ContractBase):
    status: Literal["error"] = "error"
    message: str


class DashboardResponse(_ContractBase):
    status: Literal["dashboard"] = "dashboard"
    spec: DashboardSpec
    timings: Timings | None = None
    thread_id: str | None = None


ApiResponse = Annotated[
    AnswerResponse | NeedsInputResponse | RefusedResponse | ErrorResponse | DashboardResponse,
    Field(discriminator="status"),
]


class MetaMetric(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    label: str
    description: str = ""
    unit: str = ""
    currency: str | None = None


class MetaDimension(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    label: str


class Capabilities(BaseModel):
    model_config = ConfigDict(extra="allow")

    rerun: bool = False
    pin: bool = False
    export: bool = False
    share: bool = False
    saved_dashboards: bool = False
    streaming_progress: bool = False


class MetaResponse(_ContractBase):
    dataset: str
    description: str = ""
    metrics: list[MetaMetric] = Field(default_factory=list)
    dimensions: list[MetaDimension] = Field(default_factory=list)
    example_questions: list[str] = Field(default_factory=list)
    capabilities: Capabilities = Field(default_factory=Capabilities)


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    status: str = "ok"
