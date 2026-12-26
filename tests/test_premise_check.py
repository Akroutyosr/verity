"""Tests for premise checking on directional questions across QA and dashboards."""
from __future__ import annotations

import json
import uuid
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from verity import config
from verity.analytics.anomalies import latest_rolling_zscore
from verity.analytics.premises import assess_premise, premise_check_fact, question_direction
from verity.api import main as api_main
from verity.api.main import app

ROOT = Path(__file__).resolve().parents[1]
BIKESHARE_LAYER = ROOT / "src" / "verity" / "semantic" / "datasets" / "bikeshare.yaml"
LUXURY_LAYER = ROOT / "src" / "verity" / "semantic" / "datasets" / "luxury.yaml"


def _patch_runtime(monkeypatch, tmp_path, dataset: str, dashboard_routing: bool):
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
        checkpoint_path=str(tmp_path / f"premise_{uuid.uuid4().hex}.sqlite"),
        sql_builder_enabled=True,
        dashboard_routing=dashboard_routing,
    )
    monkeypatch.setattr("verity.agent.nodes.settings", runtime)
    monkeypatch.setattr("verity.agent.runner.settings", runtime)
    monkeypatch.setattr("verity.dashboard.execution.settings", runtime)
    monkeypatch.setattr("verity.dashboard.planner.settings", runtime)
    monkeypatch.setattr(api_main, "settings", runtime)
    return runtime


def _ask(
    fake_llm,
    monkeypatch,
    tmp_path,
    *,
    dataset: str,
    dashboard_routing: bool,
    question: str,
    understand: dict,
):
    _patch_runtime(monkeypatch, tmp_path, dataset, dashboard_routing)
    fake_llm(
        {
            "understand": json.dumps(understand),
            "match": json.dumps({"mentions": []}),
            "respond": "The query returned rows.",
        }
    )
    return TestClient(app).post("/ask", json={"question": question}).json()


def _premise_fact(body: dict) -> dict:
    if body.get("status") == "dashboard":
        return next(f for f in body["spec"]["facts"] if f["id"] == "premise_check")
    return next(f for f in body["analysis"]["facts"] if f["id"] == "premise_check")


def test_premise_unit_opposite_and_normal_variation():
    assert question_direction("Why did trips drop?") == "down"
    assert question_direction("Why did trips rise?") == "up"
    assert question_direction("What changed in trips?") is None
    opposite = assess_premise(
        "Why did trips drop?",
        "trips",
        6433.0,
        6045.0,
        variation={"z_score": 0.024, "threshold": 2.0},
        opposing_segment="W 34 St & 8 Ave",
        opposing_change=-71.0,
    )
    assert opposite is not None
    assert opposite["premise_false"] is True
    assert opposite["reason"] == "opposite_direction"
    assert opposite["statement"] == (
        "Total trips did not drop: they rose 6.4% (+388). "
        "The largest decline was W 34 St & 8 Ave (-71)."
    )
    normal = assess_premise(
        "Why did trips rise?",
        "trips",
        6433.0,
        6045.0,
        variation={"z_score": 0.024, "threshold": 2.0},
        opposing_segment="W 34 St & 8 Ave",
        opposing_change=-71.0,
    )
    assert normal is not None
    assert normal["premise_false"] is True
    assert normal["reason"] == "within_normal_variation"
    assert normal["statement"] == (
        "Total trips did not rise meaningfully: they rose 6.4% (+388), "
        "which is within normal variation. The largest decline was "
        "W 34 St & 8 Ave (-71)."
    )
    fact = premise_check_fact(opposite, "trips")
    assert fact["id"] == "premise_check"
    assert fact["evidence"]["premise_false"] is True
    assert fact["evidence"]["variation_zscore"] == pytest.approx(0.024)


def test_latest_rolling_zscore_returns_finite_score():
    score = latest_rolling_zscore([1.0, 3.0, 2.0, 8.0], window=3)
    assert score is not None
    assert isinstance(score, float)


def test_qa_bikeshare_false_total_premises(
    fake_llm, monkeypatch, tmp_path
):
    understand = {
        "intent": "data",
        "metrics": ["trips"],
        "dimensions": [],
        "filters": {},
        "time_range": "May 5-18, 2025",
        "clarification": None,
    }
    dropped = _ask(
        fake_llm,
        monkeypatch,
        tmp_path,
        dataset="bikeshare",
        dashboard_routing=False,
        question="Why did total trips drop in May 5-18, 2025?",
        understand=understand,
    )
    assert dropped["status"] == "answer", dropped
    fact = _premise_fact(dropped)
    assert fact["evidence"]["premise_false"] is True
    assert fact["evidence"]["reason"] == "opposite_direction"
    assert fact["evidence"]["variation"]["z_score"] == pytest.approx(0.024, abs=0.01)
    statement = (
        "Total trips did not drop: they rose 6.4% (+388). "
        "The largest decline was W 34 St & 8 Ave (-71)."
    )
    assert fact["label"] == statement
    assert dropped["answer"].startswith(statement)
    assert any(statement in note for note in dropped["analysis"]["notes"])

    rose = _ask(
        fake_llm,
        monkeypatch,
        tmp_path,
        dataset="bikeshare",
        dashboard_routing=False,
        question="Why did total trips rise in May 5-18, 2025?",
        understand=understand,
    )
    assert rose["status"] == "answer", rose
    fact = _premise_fact(rose)
    assert fact["evidence"]["premise_false"] is True
    assert fact["evidence"]["reason"] == "within_normal_variation"
    statement = (
        "Total trips did not rise meaningfully: they rose 6.4% (+388), "
        "which is within normal variation. The largest decline was "
        "W 34 St & 8 Ave (-71)."
    )
    assert fact["label"] == statement
    assert rose["answer"].startswith(statement)


def test_qa_bikeshare_station_premises(fake_llm, monkeypatch, tmp_path):
    understand = {
        "intent": "data",
        "metrics": ["trips"],
        "dimensions": [],
        "filters": {},
        "time_range": "May 5-18, 2025",
        "clarification": None,
    }
    dropped = _ask(
        fake_llm,
        monkeypatch,
        tmp_path,
        dataset="bikeshare",
        dashboard_routing=False,
        question="Why did trips drop at W 34 St & 8 Ave in May 5-18, 2025?",
        understand=understand,
    )
    assert dropped["status"] == "answer", dropped
    fact = _premise_fact(dropped)
    assert fact["evidence"]["premise_false"] is False
    assert fact["evidence"]["actual_direction"] == "down"
    assert fact["evidence"]["variation"]["z_score"] == pytest.approx(-5.41, abs=0.1)
    assert fact["label"] == (
        "Premise confirmed: Total trips in W 34 St & 8 Ave fell 48.6% (-71)."
    )

    rose = _ask(
        fake_llm,
        monkeypatch,
        tmp_path,
        dataset="bikeshare",
        dashboard_routing=False,
        question="Why did trips rise at W 34 St & 8 Ave in May 5-18, 2025?",
        understand=understand,
    )
    assert rose["status"] == "answer", rose
    fact = _premise_fact(rose)
    assert fact["evidence"]["premise_false"] is True
    assert fact["evidence"]["reason"] == "opposite_direction"
    assert fact["label"] == (
        "Total trips in W 34 St & 8 Ave did not rise: they fell 48.6% (-71)."
    )
    assert rose["answer"].startswith(fact["label"])


def test_qa_luxury_dubai_premises(fake_llm, monkeypatch, tmp_path):
    understand = {
        "intent": "data",
        "metrics": ["net_revenue_eur"],
        "dimensions": [],
        "filters": {},
        "time_range": "July-August 2025",
        "clarification": None,
    }
    dropped = _ask(
        fake_llm,
        monkeypatch,
        tmp_path,
        dataset="luxury",
        dashboard_routing=False,
        question="Why did net revenue drop in Dubai in July-August 2025?",
        understand=understand,
    )
    assert dropped["status"] == "answer", dropped
    fact = _premise_fact(dropped)
    assert fact["evidence"]["premise_false"] is False
    assert fact["evidence"]["actual_direction"] == "down"
    assert fact["label"] == (
        "Premise confirmed: Net revenue in Dubai fell 54.0% (-434,241.84)."
    )

    rose = _ask(
        fake_llm,
        monkeypatch,
        tmp_path,
        dataset="luxury",
        dashboard_routing=False,
        question="Why did net revenue rise in Dubai in July-August 2025?",
        understand=understand,
    )
    assert rose["status"] == "answer", rose
    fact = _premise_fact(rose)
    assert fact["evidence"]["premise_false"] is True
    assert fact["evidence"]["reason"] == "opposite_direction"
    assert fact["label"] == (
        "Net revenue in Dubai did not rise: it fell 54.0% (-434,241.84)."
    )
    assert rose["answer"].startswith(fact["label"])


def test_dashboard_bikeshare_false_premises(fake_llm, monkeypatch, tmp_path):
    understand = {
        "intent": "data",
        "metrics": ["trips"],
        "dimensions": [],
        "filters": {},
        "time_range": "May 5-18, 2025",
        "clarification": None,
    }
    dropped = _ask(
        fake_llm,
        monkeypatch,
        tmp_path,
        dataset="bikeshare",
        dashboard_routing=True,
        question="Why did total trips drop in May 5-18, 2025?",
        understand=understand,
    )
    assert dropped["status"] == "dashboard", dropped
    spec = dropped["spec"]
    fact = _premise_fact(dropped)
    assert fact["evidence"]["premise_false"] is True
    statement = (
        "Total trips did not drop: they rose 6.4% (+388). "
        "The largest decline was W 34 St & 8 Ave (-71)."
    )
    assert spec["headline"] == statement
    assert statement in spec["notes"]
    assert any(
        f["id"] == "premise_highlight_largest_increase"
        or (
            str(f["id"]).startswith("driver_")
            and (f.get("evidence") or {}).get("segment") == "casual"
            and float(f.get("value") or 0) > 0
        )
        for f in spec["facts"]
    )
    waterfall = next(p for p in spec["panels"] if p["type"] == "waterfall")
    assert waterfall["rows"][0]["segment"] == "W 34 St & 8 Ave"

    rose = _ask(
        fake_llm,
        monkeypatch,
        tmp_path,
        dataset="bikeshare",
        dashboard_routing=True,
        question="Why did total trips rise in May 5-18, 2025?",
        understand=understand,
    )
    assert rose["status"] == "dashboard", rose
    spec = rose["spec"]
    statement = (
        "Total trips did not rise meaningfully: they rose 6.4% (+388), "
        "which is within normal variation. The largest decline was "
        "W 34 St & 8 Ave (-71)."
    )
    assert spec["headline"] == statement
    assert any(f["id"] == "premise_highlight_largest_decline" for f in spec["facts"])


def test_dashboard_station_and_luxury_premises(fake_llm, monkeypatch, tmp_path):
    bike_understand = {
        "intent": "data",
        "metrics": ["trips"],
        "dimensions": [],
        "filters": {},
        "time_range": "May 5-18, 2025",
        "clarification": None,
    }
    station = _ask(
        fake_llm,
        monkeypatch,
        tmp_path,
        dataset="bikeshare",
        dashboard_routing=True,
        question="Why did trips rise at W 34 St & 8 Ave in May 5-18, 2025?",
        understand=bike_understand,
    )
    assert station["status"] == "dashboard", station
    assert station["spec"]["headline"].startswith(
        "Total trips in W 34 St & 8 Ave did not rise: they fell 48.6% (-71)."
    )

    luxury_understand = {
        "intent": "data",
        "metrics": ["net_revenue_eur"],
        "dimensions": [],
        "filters": {},
        "time_range": "July-August 2025",
        "clarification": None,
    }
    dropped = _ask(
        fake_llm,
        monkeypatch,
        tmp_path,
        dataset="luxury",
        dashboard_routing=True,
        question="Why did net revenue drop in Dubai in July-August 2025?",
        understand=luxury_understand,
    )
    assert dropped["status"] == "dashboard", dropped
    assert dropped["spec"]["headline"].startswith("Net revenue moved from")
    assert _premise_fact(dropped)["evidence"]["premise_false"] is False

    rose = _ask(
        fake_llm,
        monkeypatch,
        tmp_path,
        dataset="luxury",
        dashboard_routing=True,
        question="Why did net revenue rise in Dubai in July-August 2025?",
        understand=luxury_understand,
    )
    assert rose["status"] == "dashboard", rose
    assert rose["spec"]["headline"] == (
        "Net revenue in Dubai did not rise: it fell 54.0% (-434,241.84)."
    )
