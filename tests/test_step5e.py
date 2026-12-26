"""Step 5e tests: UI metadata and shipped example-question smoke coverage."""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from verity import config
from verity.api import main as api_main
from verity.api.main import app
from verity.semantic.loader import load_semantic_layer

ROOT = Path(__file__).resolve().parents[1]
LAYERS = {
    "bikeshare": ROOT / "src" / "verity" / "semantic" / "datasets" / "bikeshare.yaml",
    "luxury": ROOT / "src" / "verity" / "semantic" / "datasets" / "luxury.yaml",
}
DBS = {
    "bikeshare": ROOT / "data" / "demo.duckdb",
    "luxury": ROOT / "data" / "luxury.duckdb",
}


@pytest.fixture(scope="session")
def dataset_paths():
    paths = {}
    for name, db in DBS.items():
        if not db.exists():
            script = "make_demo_data.py" if name == "bikeshare" else "make_luxury_data.py"
            subprocess.run(
                [sys.executable, str(ROOT / "scripts" / script)],
                cwd=ROOT,
                check=True,
            )
        paths[name] = (db, LAYERS[name])
    return paths


@pytest.fixture
def patched_runtime(monkeypatch, tmp_path):
    def patch(dataset: str, db: Path, layer: Path):
        runtime = replace(
            config.settings,
            dataset=dataset,
            db_path=str(db),
            semantic_layer=str(layer),
            checkpoint_path=str(tmp_path / f"checkpoints_{dataset}.sqlite"),
            sql_builder_enabled=True,
        )
        monkeypatch.setattr("verity.agent.nodes.settings", runtime)
        monkeypatch.setattr("verity.agent.runner.settings", runtime)
        monkeypatch.setattr(api_main, "settings", runtime)
        return runtime

    return patch


def test_meta_exposes_dataset_summary_without_pii(monkeypatch):
    client = TestClient(app)
    for dataset, layer_path in LAYERS.items():
        layer = load_semantic_layer(layer_path)
        monkeypatch.setattr(
            api_main,
            "settings",
            replace(
                config.settings,
                dataset=dataset,
                semantic_layer=str(layer_path),
            ),
        )
        response = client.get("/meta")
        assert response.status_code == 200
        body = response.json()
        assert body["dataset"] == layer.name
        assert body["description"] == layer.description
        assert body["contract_version"] == "1"
        assert body["notes"] == []
        assert body["metrics"] == [
            {
                "name": m.name,
                "label": m.label or m.name.replace("_", " ").title(),
                "description": m.description,
                "unit": m.unit,
                "currency": (
                    m.unit if len(m.unit) == 3 and m.unit.isalpha() and m.unit.isupper() else None
                ),
            }
            for m in layer.metrics
        ]
        assert body["dimensions"] == [
            {"name": d.name, "label": d.label or d.name.replace("_", " ").title()}
            for d in layer.dimensions
        ]
        assert body["example_questions"] == layer.meta_example_questions
        assert len(body["example_questions"]) == 6
        assert body["capabilities"] == {
            "rerun": False,
            "pin": False,
            "export": False,
            "share": False,
            "saved_dashboards": False,
            "streaming_progress": False,
        }
        serialized = json.dumps(body).casefold()
        assert "full_name" not in serialized
        assert "email" not in serialized
        assert "client names" not in serialized


def test_every_example_question_runs_with_mocked_llm_and_real_validator(
    fake_llm,
    dataset_paths,
    patched_runtime,
):
    client = TestClient(app)
    for dataset, paths in dataset_paths.items():
        layer = load_semantic_layer(paths[1])
        patched_runtime(dataset, paths[0], paths[1])
        understand_responses = {
            layer.example_questions[1]: {
                "intent": "data",
                "metrics": ["trips"] if dataset == "bikeshare" else ["transactions"],
                "dimensions": [],
                "filters": {},
                "time_range": "2024",
                "clarification": None,
            },
            layer.example_questions[2]: {
                "intent": "data",
                "metrics": (
                    ["avg_duration_min"] if dataset == "bikeshare" else ["net_revenue_eur"]
                ),
                "dimensions": [] if dataset == "bikeshare" else ["region"],
                "filters": {},
                "time_range": "2024" if dataset == "bikeshare" else "2025",
                "clarification": None,
            },
            layer.example_questions[3]: {
                "intent": "data",
                "metrics": ["trips"] if dataset == "bikeshare" else ["net_revenue_eur"],
                "dimensions": ["station"] if dataset == "bikeshare" else ["boutique"],
                "filters": {},
                "time_range": "2024" if dataset == "bikeshare" else "2025",
                "clarification": None,
            },
            layer.example_questions[4]: {
                "intent": "data",
                "metrics": ["trips"] if dataset == "bikeshare" else ["net_revenue_eur"],
                "dimensions": ["user_type"] if dataset == "bikeshare" else ["region"],
                "filters": {},
                "time_range": "2024" if dataset == "bikeshare" else "2025",
                "clarification": None,
            },
            layer.example_questions[5]: {
                "intent": "ambiguous",
                "metrics": [],
                "dimensions": [],
                "filters": {},
                "time_range": None,
                "clarification": "Which metric and period should I use?",
            },
            layer.example_questions[6]: {
                "intent": "data",
                "metrics": ["trips"] if dataset == "bikeshare" else ["net_revenue_eur"],
                "dimensions": [],
                "filters": {},
                "time_range": "2024" if dataset == "bikeshare" else "2025",
                "clarification": None,
            },
            layer.example_questions[7]: {
                "intent": "data",
                "metrics": ["trips"] if dataset == "bikeshare" else ["transactions"],
                "dimensions": [],
                "filters": {},
                "time_range": "2024" if dataset == "bikeshare" else "2025",
                "clarification": None,
            },
            layer.example_questions[8]: {
                "intent": "data",
                "metrics": ["trips"] if dataset == "bikeshare" else ["net_revenue_eur"],
                "dimensions": ["neighborhood"] if dataset == "bikeshare" else ["category"],
                "filters": {},
                "time_range": "2024" if dataset == "bikeshare" else "2025",
                "clarification": None,
            },
            layer.example_questions[9]: {
                "intent": "data",
                "metrics": ["trips"] if dataset == "bikeshare" else ["net_revenue_eur"],
                "dimensions": [],
                "filters": {},
                "time_range": "2025",
                "clarification": None,
            },
            layer.example_questions[10]: {
                "intent": "data",
                "metrics": ["trips"] if dataset == "bikeshare" else ["net_revenue_eur"],
                "dimensions": [],
                "filters": {},
                "time_range": (
                    "May 5-18, 2025" if dataset == "bikeshare" else "July-August 2025"
                ),
                "clarification": None,
            },
            layer.example_questions[11]: {
                "intent": "data",
                "metrics": ["trips"] if dataset == "bikeshare" else ["net_revenue_eur"],
                "dimensions": ["user_type"] if dataset == "bikeshare" else ["region"],
                "filters": {},
                "time_range": "2024",
                "clarification": None,
            },
            layer.example_questions[12]: {
                "intent": "data",
                "metrics": ["trips"] if dataset == "bikeshare" else ["net_revenue_eur"],
                "dimensions": ["neighborhood"] if dataset == "bikeshare" else ["category"],
                "filters": {},
                "time_range": "May 2025" if dataset == "bikeshare" else "2025",
                "clarification": None,
            },
        }

        def understand(kwargs, responses=understand_responses):
            return json.dumps(responses[kwargs["user"]])

        fake_llm(
            {
                "understand": understand,
                "match": json.dumps({"mentions": []}),
                "respond": "The query returned rows.",
            }
        )
        for index, question in enumerate(layer.example_questions):
            response = client.post("/ask", json={"question": question})
            assert response.status_code == 200, question
            body = response.json()
            dashboard_indexes = {4, 5, 6, 7, 8, 9, 10, 11, 12}
            expected = (
                "dashboard"
                if index in dashboard_indexes
                else "answer"
            )
            assert body["status"] == expected, (dataset, question, body)
            if expected == "answer":
                assert body["sql_path"] == "builder"
                assert body["sql"]
                assert body["rows"]
            else:
                assert body["spec"]["panels"]
                assert body["spec"]["facts"]
                if index == 5:
                    assert any("No period given" in n for n in body["spec"]["notes"])


def test_streamlit_chart_rules_and_summary():
    pytest.importorskip("streamlit")
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "verity_streamlit_app", ROOT / "app" / "streamlit_app.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    monthly = {
        "columns": ["month", "trips"],
        "display_rows": [
            {"month": "2025-01", "trips": "7,390"},
            {"month": "2025-02", "trips": "7,174"},
        ],
    }
    line = module.build_chart_spec(monthly)
    assert line is not None and line["kind"] == "line"
    assert list(line["frame"]["trips"]) == [7390.0, 7174.0]

    by_type = {
        "columns": ["user_type", "trips"],
        "display_rows": [
            {"user_type": "member", "trips": "1,000"},
            {"user_type": "casual", "trips": "500"},
        ],
    }
    bar = module.build_chart_spec(by_type)
    assert bar is not None and bar["kind"] == "bar"

    extra_columns = {
        "columns": ["month", "user_type", "trips"],
        "display_rows": [{"month": "2025-01", "user_type": "member", "trips": "1"}],
    }
    assert module.build_chart_spec(extra_columns) is None
    non_numeric = {
        "columns": ["month", "label"],
        "display_rows": [{"month": "2025-01", "label": "n/a"}],
    }
    assert module.build_chart_spec(non_numeric) is None

    answer = "There were 10 trips.\n\n| trips |\n| --- |\n| 10 |\n\nSQL:\n```sql\nSELECT 1\n```"
    assert module.first_paragraph(answer) == "There were 10 trips."
    assert module._path_label({"sql_path": "builder"}) == "builder"
    assert module._path_label({"sql_path": "llm", "repairs": [{"rule": "x"}]}) == "repaired"
