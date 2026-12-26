"""Step 6c tests: date-range parsing, time coverage, and why-flow routing."""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from verity import config
from verity.api import main as api_main
from verity.api.main import app
from verity.resolve.constraints import extract_time_constraints
from verity.semantic.loader import load_semantic_layer
from verity.sql.validator import check_conformance

ROOT = Path(__file__).resolve().parents[1]
LUXURY_LAYER = ROOT / "src" / "verity" / "semantic" / "datasets" / "luxury.yaml"
BIKESHARE_LAYER = ROOT / "src" / "verity" / "semantic" / "datasets" / "bikeshare.yaml"


@pytest.fixture(scope="session")
def luxury_layer():
    return load_semantic_layer(LUXURY_LAYER)


@pytest.fixture(scope="session")
def bikeshare_layer():
    return load_semantic_layer(BIKESHARE_LAYER)


@pytest.fixture
def runtime(monkeypatch, luxury_paths, tmp_path):
    luxury_db, _ = luxury_paths

    def patch(dataset: str, db_path: Path, layer_path: Path):
        value = replace(
            config.settings,
            dataset=dataset,
            db_path=str(db_path),
            semantic_layer=str(layer_path),
            checkpoint_path=str(tmp_path / f"step6c_{dataset}.sqlite"),
            sql_builder_enabled=True,
            dashboard_routing=False,
        )
        monkeypatch.setattr("verity.agent.nodes.settings", value)
        monkeypatch.setattr("verity.agent.runner.settings", value)
        monkeypatch.setattr(api_main, "settings", value)
        return value

    patch.luxury_db = luxury_db
    return patch


DATE_CASES = [
    ("Why did net revenue drop in Dubai in July-August 2025?", "2025-07-01", "2025-09-01"),
    ("Why did net revenue drop in Dubai from July to August 2025?", "2025-07-01", "2025-09-01"),
    ("Why did net revenue drop in Dubai in Jul-Aug 2025?", "2025-07-01", "2025-09-01"),
    ("Why did net revenue drop in Dubai from July through August 2025?", "2025-07-01", "2025-09-01"),
    ("Why did net revenue drop in Dubai between July and August 2025?", "2025-07-01", "2025-09-01"),
    ("What drove the change in Leather Goods units in Q3 2025?", "2025-07-01", "2025-10-01"),
    ("What drove the change in Leather Goods units in 2025 Q3?", "2025-07-01", "2025-10-01"),
    ("What drove the change in Leather Goods units in Q4 2025?", "2025-10-01", "2026-01-01"),
    ("What drove the change in Leather Goods units in H1 2025?", "2025-01-01", "2025-07-01"),
    ("What drove the change in Leather Goods units in H2 2024?", "2024-07-01", "2025-01-01"),
    ("What drove the change in 2025 H1?", "2025-01-01", "2025-07-01"),
    ("Why did trips drop in May 5-18, 2025?", "2025-05-05", "2025-05-19"),
    ("Why did trips drop in May 5 and May 18, 2025?", "2025-05-05", "2025-05-19"),
    ("Why did trips drop in May 5 through May 18, 2025?", "2025-05-05", "2025-05-19"),
    ("Why did trips drop between May 5 and May 18, 2025?", "2025-05-05", "2025-05-19"),
    ("Why did trips drop between 2025-05-05 and 2025-05-18?", "2025-05-05", "2025-05-19"),
    ("Why did trips drop from 2025-05-05 to 2025-05-18?", "2025-05-05", "2025-05-19"),
    ("Why did trips drop from May 5 to June 18, 2025?", "2025-05-05", "2025-06-19"),
    ("Why did trips drop between May 5 and June 18, 2025?", "2025-05-05", "2025-06-19"),
    ("Why did trips drop in Nov 2024 - Feb 2025?", "2024-11-01", "2025-03-01"),
    ("Why did trips drop in November 2024 to February 2025?", "2024-11-01", "2025-03-01"),
    ("Why did trips drop in December-January 2025?", "2024-12-01", "2025-02-01"),
    ("Why did trips drop in 2025 Jul-Aug?", "2025-07-01", "2025-09-01"),
    ("Why did trips drop in 2024 Jan-Feb?", "2024-01-01", "2024-03-01"),
    ("Why did trips drop in 2025 July through August?", "2025-07-01", "2025-09-01"),
    ("Why did trips drop in 2024?", "2024-01-01", "2025-01-01"),
    ("Why did trips drop in January 2024?", "2024-01-01", "2024-02-01"),
    ("Why did trips drop in 2025-07-01 to 2025-08-31?", "2025-07-01", "2025-09-01"),
    ("Why did trips drop last quarter?", "2025-07-01", "2025-10-01"),
    ("Why did trips drop last month?", "2025-11-01", "2025-12-01"),
    ("Why did trips drop last year?", "2024-01-01", "2025-01-01"),
]


@pytest.mark.parametrize("question,start,end", DATE_CASES)
def test_time_range_parser_never_returns_narrower_window(
    question, start, end, luxury_layer
):
    constraints = extract_time_constraints(
        question,
        luxury_layer,
        anchor_date=date(2025, 12, 31),
    )
    assert len(constraints) == 1, (question, constraints)
    constraint = constraints[0]
    assert (constraint["start"], constraint["end"]) == (start, end), question


def test_time_parser_reads_anchor_from_dataset_when_not_supplied(luxury_layer, luxury_paths):
    db_path, _ = luxury_paths
    constraints = extract_time_constraints(
        "Why did trips drop last quarter?",
        luxury_layer,
        db_path=str(db_path),
    )
    assert [(c["start"], c["end"]) for c in constraints] == [("2025-07-01", "2025-10-01")]


def test_conformance_rejects_narrower_sql_window(luxury_layer):
    constraint = {
        "kind": "time",
        "table": "transactions",
        "column": "sold_at",
        "start": "2025-07-01",
        "end": "2025-09-01",
        "label": "July-August 2025",
    }
    sql = (
        "SELECT SUM(net_amount * fx_to_eur) AS net_revenue_eur "
        "FROM transactions "
        "WHERE transactions.sold_at >= '2025-08-01' "
        "AND transactions.sold_at < '2025-09-01'"
    )
    errors = check_conformance(
        sql,
        [constraint],
        {},
        luxury_layer.table_columns(),
    )
    joined = " ".join(errors)
    assert "2025-07-01" in joined and "2025-09-01" in joined
    assert "2025-08-01" in joined
    assert "cover" in joined.lower() or "range" in joined.lower()


def _ask(fake_llm, question: str, understand: dict, runtime):
    fake_llm(
        {
            "understand": json.dumps(understand),
            "match": json.dumps({"mentions": []}),
            "respond": "The query returned rows.",
        }
    )
    return TestClient(app).post("/ask", json={"question": question}).json()


@pytest.mark.parametrize(
    "question,understand,expected_start,expected_end,expected_current,expected_previous",
    [
        (
            "Why did net revenue drop in Dubai in July-August 2025?",
            {
                "intent": "data",
                "metrics": ["net_revenue_eur"],
                "dimensions": [],
                "filters": {},
                "time_range": "July-August 2025",
                "clarification": None,
            },
            "2025-07-01",
            "2025-09-01",
            370554.04,
            804795.87,
        ),
        (
            "Why did net revenue drop in Dubai from July to August 2025?",
            {
                "intent": "data",
                "metrics": ["net_revenue_eur"],
                "dimensions": [],
                "filters": {},
                "time_range": "July to August 2025",
                "clarification": None,
            },
            "2025-07-01",
            "2025-09-01",
            370554.04,
            804795.87,
        ),
        (
            "What drove the change in Leather Goods units in Q3 2025?",
            {
                "intent": "data",
                "metrics": ["units"],
                "dimensions": [],
                "filters": {},
                "time_range": "Q3 2025",
                "clarification": None,
            },
            "2025-07-01",
            "2025-10-01",
            4756.0,
            7223.0,
        ),
    ],
)
def test_luxury_why_api_covers_full_window_and_returns_drivers(
    question,
    understand,
    expected_start,
    expected_end,
    expected_current,
    expected_previous,
    fake_llm,
    runtime,
    luxury_paths,
):
    db_path, _ = luxury_paths
    runtime("luxury", db_path, LUXURY_LAYER)
    body = _ask(fake_llm, question, understand, runtime)
    assert body["status"] == "answer", body
    assert body["sql"].count("sold_at") >= 2, body["sql"]
    assert f"'{expected_start}'" in body["sql"]
    assert f"'{expected_end}'" in body["sql"]
    analysis = body["analysis"]
    assert analysis["facts"]
    summary = next(f for f in analysis["facts"] if f["id"] == "why_summary")
    assert summary["evidence"]["current_total"] == pytest.approx(expected_current, abs=1)
    assert summary["evidence"]["previous_total"] == pytest.approx(expected_previous, abs=1)
    drivers = [
        f for f in analysis["facts"] if str(f["id"]).startswith("driver_")
    ]
    assert 1 <= len(drivers) <= 3
    filtered_dimension = (
        "category" if "Leather Goods" in question else "city"
    )
    assert all(f["evidence"].get("dimension") != filtered_dimension for f in drivers)
    notes = " ".join(analysis["notes"])
    assert expected_start in notes and expected_end in notes
    if "Dubai" in question:
        assert any("dubai" in f["label"].lower() and f["direction"] == "down" for f in drivers)
        assert (
            f"Net revenue (EUR) in Dubai, {understand['time_range']}:"
            in body["answer"]
        )
    else:
        assert "Units in Leather Goods, Q3 2025:" in body["answer"]


def test_bikeshare_why_api_recovers_planted_station_as_top_driver(
    fake_llm, runtime, demo_paths
):
    db_path, truths_path = demo_paths
    truths = json.loads(truths_path.read_text(encoding="utf-8"))
    drop = truths["station_drop"]
    runtime("bikeshare", db_path, BIKESHARE_LAYER)
    question = (
        f"Why did trips drop between {drop['start_date']} and {drop['end_date']}?"
    )
    body = _ask(
        fake_llm,
        question,
        {
            "intent": "data",
            "metrics": ["trips"],
            "dimensions": [],
            "filters": {},
            "time_range": "May 5-18, 2025",
            "clarification": None,
        },
        runtime,
    )
    assert body["status"] == "answer", body
    assert "'2025-05-05'" in body["sql"]
    assert "'2025-05-19'" in body["sql"]
    analysis = body["analysis"]
    assert any(f["id"] == "why_summary" for f in analysis["facts"])
    drivers = [f for f in analysis["facts"] if str(f["id"]).startswith("driver_")]
    assert drivers
    assert drop["station_name"] in drivers[0]["label"]
    assert drivers[0]["evidence"]["segment"] == drop["station_name"]
    assert drivers[0]["evidence"]["current"] == drop["trips_during_window"]
    assert drivers[0]["evidence"]["previous"] == drop["trips_prior_14_days"]
    notes = " ".join(analysis["notes"])
    assert "2025-05-05" in notes and "2025-05-19" in notes
