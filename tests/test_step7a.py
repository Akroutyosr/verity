"""Step 7a tests: code-first dashboard planner, execution, layout, and API."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from verity import config
from verity.agent import nodes
from verity.api import main as api_main
from verity.api.main import app
from verity.dashboard import execution
from verity.dashboard.layout import assemble_dashboard, reconcile_panels
from verity.dashboard.planner import (
    build_dashboard_plan,
    detect_mode,
    is_dashboard_question,
)
from verity.dashboard.spec import DashboardSpec, Panel, validate_spec_metrics
from verity.resolve.constraints import extract_time_constraints
from verity.resolve.index import build_entity_index
from verity.semantic.loader import load_semantic_layer

ROOT = Path(__file__).resolve().parents[1]
BIKESHARE_LAYER = ROOT / "src" / "verity" / "semantic" / "datasets" / "bikeshare.yaml"
LUXURY_LAYER = ROOT / "src" / "verity" / "semantic" / "datasets" / "luxury.yaml"


def _patch_runtime(monkeypatch, tmp_path, *, dataset="bikeshare", dashboard_routing=True):
    if dataset == "luxury":
        db_path = ROOT / "data" / "luxury.duckdb"
        layer_path = LUXURY_LAYER
    else:
        db_path = ROOT / "data" / "demo.duckdb"
        layer_path = BIKESHARE_LAYER
    runtime = replace(
        config.settings,
        dataset=dataset,
        db_path=str(db_path),
        semantic_layer=str(layer_path),
        checkpoint_path=str(tmp_path / f"step7a_{dataset}.sqlite"),
        sql_builder_enabled=True,
        dashboard_routing=dashboard_routing,
    )
    monkeypatch.setattr("verity.agent.nodes.settings", runtime)
    monkeypatch.setattr("verity.agent.runner.settings", runtime)
    monkeypatch.setattr("verity.dashboard.execution.settings", runtime)
    monkeypatch.setattr("verity.dashboard.planner.settings", runtime)
    monkeypatch.setattr(api_main, "settings", runtime)
    return runtime


@pytest.fixture(scope="module")
def layers():
    return {
        "bikeshare": load_semantic_layer(BIKESHARE_LAYER),
        "luxury": load_semantic_layer(LUXURY_LAYER),
    }


@pytest.mark.parametrize(
    "question",
    [
        "Show me a dashboard overview of trips in 2025.",
        "Give me an overview of net revenue in 2025.",
        "How are we doing on trips in 2025?",
        "Show me sales performance for 2025.",
        "Monitor trips in May 2025.",
        "Diagnose the net revenue trend in 2025.",
        "Why did trips drop in May 5-18, 2025?",
        "What drove the change in trips by station in 2025?",
        "What caused net revenue to change in 2025?",
        "What should we do about trips in 2025?",
        "Compare trips by user type in 2024 vs 2025.",
    ],
)
def test_dashboard_cues_route_to_dashboard_mode(question):
    assert is_dashboard_question(question)
    assert detect_mode(question, dashboard_routing=True) == "dashboard"


def test_non_dashboard_and_verify_modes():
    assert detect_mode("How many trips in 2025?", dashboard_routing=True) == "qa"
    assert detect_mode("Why did trips drop in 2025?", dashboard_routing=False) == "qa"
    assert detect_mode("Verify the trips total for 2025", dashboard_routing=True) == "verify"


def test_planner_is_deterministic_bounded_and_dataset_agnostic(layers):
    layer = layers["luxury"]
    parsed = {
        "metrics": ["net_revenue_eur"],
        "dimensions": [],
        "filters": {},
        "time_range": "July-August 2025",
    }
    constraints = extract_time_constraints(
        "Why did net revenue drop in Dubai in July-August 2025?",
        layer,
        parsed,
        db_path=str(ROOT / "data" / "luxury.duckdb"),
    )
    plan = build_dashboard_plan(
        "Why did net revenue drop in Dubai in July-August 2025?",
        layer,
        parsed,
        constraints,
    )
    assert not plan["needs_clarification"]
    assert plan["template"] == "diagnose"
    assert 3 <= len(plan["panels"]) <= 7
    assert {p["type"] for p in plan["panels"]} <= {
        "kpi_row",
        "line",
        "bar",
        "waterfall",
        "histogram",
        "scatter",
        "table",
        "delta_table",
    }
    assert [p["id"] for p in plan["panels"]] == list(range(1, len(plan["panels"]) + 1))
    assert plan["panels"][0]["window"]["start"] == "2025-07-01"
    assert plan["panels"][0]["previous_window"]["start"] == "2025-05-01"
    assert any(p["mode"] == "fx_waterfall" for p in plan["panels"])
    assert any(p["mode"] == "volume_basket" for p in plan["panels"])
    assert any(p["mode"] == "delta_table" for p in plan["panels"])
    assert len(plan["panels"]) == 7
    assert plan["panel_timeout_s"] > 0
    assert all(p["metrics"][0] == "net_revenue_eur" for p in plan["panels"])


def test_planner_clarifies_missing_metric_and_defaults_missing_period(layers):
    layer = layers["bikeshare"]
    missing_metric = build_dashboard_plan("Why did it change?", layer, {}, [])
    assert missing_metric["needs_clarification"]
    assert missing_metric["clarification_context"]["kind"] == "metric"
    assert missing_metric["panels"] == []

    parsed = {
        "metrics": ["trips"],
        "dimensions": [],
        "filters": {},
        "time_range": None,
    }
    defaulted = build_dashboard_plan("Why did trips drop?", layer, parsed, [])
    assert not defaulted["needs_clarification"]
    assert defaulted["current_window"] is not None
    assert any("No period given; using " in note for note in defaulted["notes"])


def test_compare_plan_uses_two_windows(layers):
    layer = layers["bikeshare"]
    parsed = {
        "metrics": ["trips"],
        "dimensions": ["user_type"],
        "filters": {},
        "time_range": "2024",
    }
    plan = build_dashboard_plan(
        "Compare trips by user type in 2024 vs 2025.",
        layer,
        parsed,
        [],
        allow_clarification=False,
    )
    assert plan["template"] == "compare"
    assert plan["current_window"]["start"] == "2025-01-01"
    assert plan["previous_window"]["start"] == "2024-01-01"
    assert len(plan["panels"]) == 3


def test_planner_ignores_time_dimension_from_parser(layers):
    layer = layers["bikeshare"]
    parsed = {
        "metrics": ["trips"],
        "dimensions": ["station", "end_station", "date"],
        "filters": {},
        "time_range": "2025",
    }
    constraints = extract_time_constraints(
        "How are we doing on trips in 2025?",
        layer,
        parsed,
        db_path=str(ROOT / "data" / "demo.duckdb"),
    )
    plan = build_dashboard_plan(
        "How are we doing on trips in 2025?", layer, parsed, constraints
    )
    assert not plan["needs_clarification"]
    assert all(p.get("by") != "date" for p in plan["panels"])
    assert all(p.get("by") != "end_station" for p in plan["panels"])
    assert any(p.get("by") == "station" for p in plan["panels"])


def test_spec_integrity_and_metric_validation(layers):
    panel = Panel(id=1, type="kpi_row", title="KPIs", metrics=["trips"])
    with pytest.raises(ValidationError):
        DashboardSpec(
            title="Bad evidence",
            headline="Bad",
            panels=[panel],
            insights=[
                {
                    "text": "Unsupported claim",
                    "evidence_panel_ids": [99],
                    "confidence": "high",
                }
            ],
        )
    with pytest.raises(ValidationError):
        DashboardSpec(
            title="Duplicate ids",
            headline="Bad",
            panels=[panel, Panel(id=1, type="table", title="Again", metrics=["trips"])],
        )
    with pytest.raises(ValidationError):
        DashboardSpec(
            title="Unknown panel type",
            headline="Bad",
            panels=[{"id": 1, "type": "pie", "title": "Pie"}],
        )
    with pytest.raises(ValidationError):
        DashboardSpec(
            title="Too many panels",
            headline="Bad",
            panels=[
                Panel(id=i, type="table", title=f"T{i}", metrics=["trips"])
                for i in range(1, 9)
            ],
        )
    layer = layers["bikeshare"]
    unknown_metric = DashboardSpec(
        title="Unknown metric",
        headline="Bad",
        panels=[Panel(id=1, type="kpi_row", title="K", metrics=["not_a_metric"])],
    )
    with pytest.raises(ValueError, match="unknown metric"):
        validate_spec_metrics(unknown_metric, layer)


def test_planted_reconciliation_mismatch_is_detected(layers):
    layer = layers["bikeshare"]
    raw_panels = [
        {
            "id": 1,
            "type": "kpi_row",
            "title": "KPI",
            "status": "ok",
            "rows": [{"metric": "trips", "current": 100.0, "previous": 90.0}],
        },
        {
            "id": 2,
            "type": "bar",
            "title": "By station",
            "status": "ok",
            "mode": "breakdown",
            "metrics": ["trips"],
            "by": "station",
            "full_breakdown": True,
            "rows": [
                {"station": "A", "current": 60.0},
                {"station": "B", "current": 30.0},
            ],
        },
    ]
    passed, facts, notes = reconcile_panels(raw_panels, layer)
    assert passed is False
    assert notes and "mismatch" in notes[0].lower()
    assert facts[0]["evidence"]["passed"] is False
    spec, error = assemble_dashboard(
        {
            "plan_id": "recon-test",
            "title": "Reconciliation test",
            "primary_metric": "trips",
            "filters": [],
        },
        [dict(p, plan_id="recon-test") for p in raw_panels],
        layer,
    )
    assert error is None and spec is not None
    assert spec.confidence != "high"
    assert any("mismatch" in note.lower() for note in spec.notes)
    assert spec.insights == [] and spec.recommendations == []


def test_parallel_failure_isolation_via_api(monkeypatch, tmp_path, fake_llm):
    _patch_runtime(monkeypatch, tmp_path, dashboard_routing=True)
    fake_llm(
        {
            "understand": json.dumps(
                {
                    "intent": "data",
                    "metrics": ["trips"],
                    "dimensions": [],
                    "filters": {},
                    "time_range": "May 5-18, 2025",
                    "clarification": None,
                }
            ),
            "match": json.dumps({"mentions": []}),
        }
    )
    original = nodes.execute_single_panel

    def flaky(panel, layer, **kwargs):
        if int(panel["id"]) == 2:
            return execution._failed_panel(panel, "planted panel failure")
        return original(panel, layer, **kwargs)

    monkeypatch.setattr(nodes, "execute_single_panel", flaky)
    response = TestClient(app).post(
        "/ask", json={"question": "Why did trips drop in May 5-18, 2025?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "dashboard", body
    spec = body["spec"]
    assert [p["id"] for p in spec["panels"]] == [1, 2, 3, 4, 5]
    assert spec["panels"][1]["status"] == "failed"
    assert spec["panels"][1]["error"] == "planted panel failure"
    assert spec["panels"][0]["status"] == "ok"
    assert spec["panels"][2]["status"] == "ok"
    assert spec["confidence"] != "high"
    assert any("failed" in reason for reason in spec["confidence_reasons"])
    assert body["thread_id"]


def test_shuffled_panel_results_assemble_deterministically(layers):
    layer = layers["bikeshare"]
    raw = [
        {"id": 2, "type": "line", "title": "B", "status": "ok", "metrics": ["trips"], "rows": [], "sql": "select 2"},
        {"id": 1, "type": "kpi_row", "title": "A", "status": "ok", "metrics": ["trips"], "rows": [], "sql": "select 1"},
    ]
    meta = {"plan_id": "p1", "title": "Ordering", "primary_metric": "trips", "filters": []}
    results = [dict(p, plan_id="p1") for p in raw]
    spec_a, err_a = assemble_dashboard(meta, results, layer)
    spec_b, err_b = assemble_dashboard(meta, list(reversed(results)), layer)
    assert err_a is None and err_b is None
    assert [p.id for p in spec_a.panels] == [1, 2]
    assert spec_a.model_dump() == spec_b.model_dump()
    assert all(p.sql for p in spec_a.panels)


def test_planted_drivers_and_kpis_real_database(layers):
    bikeshare = layers["bikeshare"]
    bike_parsed = {
        "metrics": ["trips"],
        "dimensions": [],
        "filters": {},
        "time_range": "May 5-18, 2025",
    }
    bike_constraints = extract_time_constraints(
        "Why did trips drop in May 5-18, 2025?",
        bikeshare,
        bike_parsed,
        db_path=str(ROOT / "data" / "demo.duckdb"),
    )
    bike_plan = build_dashboard_plan(
        "Why did trips drop in May 5-18, 2025?",
        bikeshare,
        bike_parsed,
        bike_constraints,
    )
    bike_results = []
    for panel in bike_plan["panels"]:
        result = execution.execute_single_panel(
            {
                **panel,
                "plan_id": bike_plan["plan_id"],
                "panel_timeout_s": bike_plan["panel_timeout_s"],
                "direction_preference": bike_plan["direction_preference"],
            },
            bikeshare,
            db_path=str(ROOT / "data" / "demo.duckdb"),
        )
        assert result["status"] == "ok", result.get("error")
        bike_results.append(result)
    bike_spec, bike_err = assemble_dashboard(
        {k: v for k, v in bike_plan.items() if k != "panels"},
        bike_results,
        bikeshare,
    )
    assert bike_err is None and bike_spec is not None
    bike_waterfall = next(p for p in bike_spec.panels if p.type == "waterfall")
    assert bike_waterfall.rows[0]["segment"] == "W 34 St & 8 Ave"
    assert "W 34 St & 8 Ave" in bike_spec.headline
    assert len(bike_spec.panels) == 5

    luxury = layers["luxury"]
    luxury_parsed = {
        "metrics": ["net_revenue_eur"],
        "dimensions": [],
        "filters": {},
        "time_range": "July-August 2025",
    }
    index = build_entity_index(luxury, str(ROOT / "data" / "luxury.duckdb"))
    from verity.resolve.constraints import resolve_constraints

    _, luxury_constraints, _ = resolve_constraints(
        "Why did net revenue drop in Dubai in July-August 2025?",
        {"Dubai": "Dubai"},
        luxury,
        index,
        parsed=luxury_parsed,
        db_path=str(ROOT / "data" / "luxury.duckdb"),
    )
    luxury_plan = build_dashboard_plan(
        "Why did net revenue drop in Dubai in July-August 2025?",
        luxury,
        luxury_parsed,
        luxury_constraints,
    )
    luxury_results = []
    for panel in luxury_plan["panels"]:
        result = execution.execute_single_panel(
            {
                **panel,
                "plan_id": luxury_plan["plan_id"],
                "panel_timeout_s": luxury_plan["panel_timeout_s"],
                "direction_preference": luxury_plan["direction_preference"],
            },
            luxury,
            db_path=str(ROOT / "data" / "luxury.duckdb"),
        )
        assert result["status"] == "ok", result.get("error")
        luxury_results.append(result)
    luxury_spec, luxury_err = assemble_dashboard(
        {k: v for k, v in luxury_plan.items() if k != "panels"},
        luxury_results,
        luxury,
    )
    assert luxury_err is None and luxury_spec is not None
    kpi_row = luxury_spec.panels[0].rows[0]
    assert kpi_row["current"] == pytest.approx(370554.04, abs=0.02)
    assert kpi_row["previous"] == pytest.approx(804795.87, abs=0.02)
    assert kpi_row["pct_change"] == pytest.approx(-53.95, abs=0.2)
    non_city_waterfalls = [
        p
        for p in luxury_spec.panels
        if p.type == "waterfall" and p.by not in {"city", "region", "country", "currency"}
    ]
    broad_fact = next((f for f in luxury_spec.facts if f["id"] == "broad_based_change"), None)
    assert broad_fact is not None or (
        non_city_waterfalls and all(len(p.rows) >= 2 for p in non_city_waterfalls)
    )
    assert all(p.by != "city" for p in luxury_spec.panels if p.type == "waterfall")
    assert luxury_spec.filters
    assert any(f.get("value") == "Dubai" for f in luxury_spec.filters)
    assert all(p.sql for p in luxury_spec.panels)

    # Unfiltered luxury diagnose: keeps planted Dubai city truth covered.
    unfiltered_constraints = extract_time_constraints(
        "Why did net revenue drop in July-August 2025?",
        luxury,
        luxury_parsed,
        db_path=str(ROOT / "data" / "luxury.duckdb"),
    )
    unfiltered_plan = build_dashboard_plan(
        "Why did net revenue drop in July-August 2025?",
        luxury,
        luxury_parsed,
        unfiltered_constraints,
    )
    unfiltered_results = []
    for panel in unfiltered_plan["panels"]:
        res = execution.execute_single_panel(
            {
                **panel,
                "plan_id": unfiltered_plan["plan_id"],
                "panel_timeout_s": unfiltered_plan["panel_timeout_s"],
                "direction_preference": unfiltered_plan["direction_preference"],
            },
            luxury,
            db_path=str(ROOT / "data" / "luxury.duckdb"),
        )
        assert res["status"] == "ok", res.get("error")
        unfiltered_results.append(res)
    unfiltered_spec, unfiltered_err = assemble_dashboard(
        {k: v for k, v in unfiltered_plan.items() if k != "panels"},
        unfiltered_results,
        luxury,
    )
    assert unfiltered_err is None and unfiltered_spec is not None
    city_waterfalls = [
        p for p in unfiltered_spec.panels if p.type == "waterfall" and p.by == "city"
    ]
    assert city_waterfalls
    negative_cities = [r for r in city_waterfalls[0].rows if float(r["change"]) < 0]
    assert negative_cities
    top_negative_city = min(negative_cities, key=lambda r: float(r["change"]))
    assert top_negative_city["segment"] == "Dubai"
    assert float(top_negative_city["change"]) < 0


def test_api_asks_dashboard_by_default_and_force_endpoint(monkeypatch, tmp_path, fake_llm):
    _patch_runtime(monkeypatch, tmp_path, dashboard_routing=True)
    fake_llm(
        {
            "understand": json.dumps(
                {
                    "intent": "data",
                    "metrics": ["trips"],
                    "dimensions": [],
                    "filters": {},
                    "time_range": "2025",
                    "clarification": None,
                }
            ),
            "match": json.dumps({"mentions": []}),
        }
    )
    package = {"question": "Show me a dashboard overview of trips in 2025."}
    body = TestClient(app).post("/ask", json=package).json()
    assert body["status"] == "dashboard"
    assert body["spec"]["panels"]

    _patch_runtime(monkeypatch, tmp_path, dashboard_routing=False)
    forced = TestClient(app).post(
        "/dashboard", json={"question": "How many trips in 2025?"}
    ).json()
    assert forced["status"] == "dashboard"
    assert forced["spec"]["panels"]


def test_pii_is_refused_in_dashboard_mode(monkeypatch, tmp_path, fake_llm):
    _patch_runtime(monkeypatch, tmp_path, dataset="luxury", dashboard_routing=True)
    fake = fake_llm({})
    response = TestClient(app).post(
        "/dashboard", json={"question": "list the names and emails of our top 10 clients"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "refused"
    assert fake.calls == []
    serialized = json.dumps(body).casefold()
    assert "full_name" not in serialized
    assert "email" not in serialized.replace("emails are protected", "")
