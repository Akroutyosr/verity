"""Step 6b tests: why analysis shape, missing-period clarification and UI analysis charts."""
from __future__ import annotations

import json
from dataclasses import replace

from fastapi.testclient import TestClient

from verity import config
from verity.api import main as api_main
from verity.api.main import app


def test_missing_period_why_uses_clarification(fake_llm, monkeypatch, tmp_path):
    runtime = replace(
        config.settings,
        dataset="bikeshare",
        db_path="data/demo.duckdb",
        semantic_layer="src/verity/semantic/datasets/bikeshare.yaml",
        checkpoint_path=str(tmp_path / "why.sqlite"),
        dashboard_routing=False,
    )
    monkeypatch.setattr("verity.agent.nodes.settings", runtime)
    monkeypatch.setattr("verity.agent.runner.settings", runtime)
    monkeypatch.setattr(api_main, "settings", runtime)
    fake_llm(
        {
            "understand": json.dumps(
                {
                    "intent": "data",
                    "metrics": ["trips"],
                    "dimensions": [],
                    "filters": {},
                    "time_range": None,
                    "clarification": None,
                }
            ),
            "match": json.dumps({"mentions": []}),
            "respond": "The query returned rows.",
        }
    )
    response = TestClient(app).post("/ask", json={"question": "Why did trips drop?"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "needs_input"
    assert body["kind"] == "time_range"
    assert body["options"]


def test_why_api_analysis_shape_and_top_dimensions(
    fake_llm, monkeypatch, tmp_path
):
    runtime = replace(
        config.settings,
        dataset="bikeshare",
        db_path="data/demo.duckdb",
        semantic_layer="src/verity/semantic/datasets/bikeshare.yaml",
        checkpoint_path=str(tmp_path / "why_answer.sqlite"),
        dashboard_routing=False,
    )
    monkeypatch.setattr("verity.agent.nodes.settings", runtime)
    monkeypatch.setattr("verity.agent.runner.settings", runtime)
    monkeypatch.setattr(api_main, "settings", runtime)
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
            "respond": "The query returned rows.",
        }
    )
    response = TestClient(app).post(
        "/ask", json={"question": "Why did total trips drop in 2025?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answer", body
    analysis = body["analysis"]
    assert set(analysis) >= {"facts", "charts", "notes"}
    assert analysis["facts"]
    for fact in analysis["facts"]:
        assert {"id", "label", "value", "unit", "direction", "evidence"} <= set(fact)
        assert fact["direction"] in {"up", "down", "flat"}
    assert any(fact["id"] == "why_summary" for fact in analysis["facts"])
    drivers = [f for f in analysis["facts"] if f["id"].startswith("driver_")]
    assert 1 <= len(drivers) <= 3


def test_ui_prefers_api_analysis_chart():
    import importlib.util
    from pathlib import Path

    module_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    spec = importlib.util.spec_from_file_location("verity_streamlit_step6b", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    response = {
        "display_rows": [{"label": "fallback", "value": "1"}],
        "columns": ["label", "value"],
        "analysis": {
            "facts": [],
            "notes": [],
            "charts": [
                {
                    "kind": "bar",
                    "x": "neighborhood",
                    "y": "trips",
                    "data": [{"neighborhood": "Midtown", "trips": 10}],
                }
            ],
        },
    }
    chart = module.build_chart_spec(response)
    assert chart is not None
    assert chart["x"] == "neighborhood"
    assert list(chart["frame"]["trips"]) == [10]
