"""Step 6 integration tests: planted-truth recovery and the analyze node."""
from __future__ import annotations

import json

import pandas as pd

from verity.agent.nodes import analyze
from verity.analytics.anomalies import detect_anomalies
from verity.analytics.drivers import driver_analysis
from verity.db.connection import connect_readonly, execute_readonly


def _query(db_path, sql: str) -> pd.DataFrame:
    con = connect_readonly(str(db_path))
    try:
        return pd.DataFrame(execute_readonly(con, sql))
    finally:
        con.close()


def test_planted_station_drop_is_recovered_as_top_driver(demo_paths):
    db_path, truths_path = demo_paths
    truths = json.loads(truths_path.read_text(encoding="utf-8"))
    drop = truths["station_drop"]
    current = _query(
        db_path,
        f"""
        SELECT s.station_name AS station, COUNT(*) AS trips
        FROM trips t
        JOIN stations s ON t.start_station_id = s.station_id
        WHERE t.started_at >= '{drop['start_date']}'
          AND t.started_at < DATE '{drop['end_date']}' + INTERVAL 1 DAY
        GROUP BY 1
        """,
    )
    previous = _query(
        db_path,
        f"""
        SELECT s.station_name AS station, COUNT(*) AS trips
        FROM trips t
        JOIN stations s ON t.start_station_id = s.station_id
        WHERE t.started_at >= DATE '{drop['start_date']}' - INTERVAL 14 DAY
          AND t.started_at < '{drop['start_date']}'
        GROUP BY 1
        """,
    )
    result = driver_analysis(current, previous, "station", "trips")
    top = result["contributions"][0]
    assert top["segment"] == drop["station_name"]
    assert top["current"] == drop["trips_during_window"]
    assert top["previous"] == drop["trips_prior_14_days"]
    assert top["change"] < 0
    negative = [row for row in result["contributions"] if row["change"] < 0]
    assert negative[0]["segment"] == drop["station_name"]
    facts = result["facts"]
    assert facts and all(fact.get("id") and fact.get("label") for fact in facts)


def test_planted_rainy_week_dip_is_recovered_by_anomaly_detector(demo_paths):
    db_path, truths_path = demo_paths
    truths = json.loads(truths_path.read_text(encoding="utf-8"))
    rainy = truths["rainy_week_dip"]
    daily = _query(
        db_path,
        """
        SELECT CAST(started_at AS DATE) AS day, COUNT(*) AS trips
        FROM trips
        GROUP BY 1
        ORDER BY 1
        """,
    )
    flagged = detect_anomalies(
        daily,
        time_col="day",
        metric_col="trips",
        window=14,
        threshold=2.0,
    )
    start = pd.Timestamp(rainy["start_date"]).date()
    end = pd.Timestamp(rainy["end_date"]).date()
    in_window = [
        point
        for point in flagged
        if start <= point["time"] <= end and point["direction"] == "dip"
    ]
    assert in_window
    assert all(point.get("score") is not None for point in in_window)
    assert min(point["score"] for point in in_window) <= -2.0
    strongest = min(in_window, key=lambda point: point["score"])
    assert strongest["direction"] == "dip"
    assert strongest["score"] <= -3.0


def test_analyze_compare_sets_serializable_period_facts_and_line_chart():
    out = analyze(
        {
            "question": "Compare monthly trips in 2024",
            "parsed": {"metrics": ["trips"], "dimensions": []},
            "result": [
                {"month": "2024-01-01", "trips": 10},
                {"month": "2024-02-01", "trips": 12},
                {"month": "2024-03-01", "trips": 9},
            ],
        }
    )
    computed = out["computed_facts"]
    assert computed["tools"] == ["compare_series"]
    assert computed["charts"] and computed["charts"][0]["kind"] == "line"
    assert all(fact.get("id") and fact.get("label") for fact in computed["facts"])
    assert any(fact["id"].startswith("period_change_") for fact in computed["facts"])
    json.dumps(computed, allow_nan=False)


def test_analyze_diagnose_runs_drivers_and_anomalies_without_llm():
    out = analyze(
        {
            "question": "Why did trips drop by station?",
            "parsed": {"metrics": ["trips"], "dimensions": ["station"]},
            "result": [
                {"station": "A", "trips": 10},
                {"station": "B", "trips": 20},
            ],
            "previous_result": [
                {"station": "A", "trips": 15},
                {"station": "B", "trips": 19},
            ],
        }
    )
    computed = out["computed_facts"]
    assert "driver_analysis" in computed["tools"]
    assert any(fact["id"].startswith("driver_") for fact in computed["facts"])
    assert computed["charts"] and computed["charts"][0]["kind"] == "bar"

    daily = analyze(
        {
            "question": "Why did daily trips drop?",
            "parsed": {"metrics": ["trips"]},
            "result": [
                {"day": f"2025-01-{day:02d}", "trips": value}
                for day, value in enumerate([100, 102, 98, 101, 99, 100, 20], start=1)
            ],
        }
    )
    tools = daily["computed_facts"]["tools"]
    assert "detect_anomalies" in tools
    assert any(
        fact["id"].startswith("anomaly_") for fact in daily["computed_facts"]["facts"]
    )


def test_analyze_distribution_empty_and_generic_result_cases():
    out = analyze(
        {
            "question": "Show the distribution of trips",
            "parsed": {"metrics": ["trips"]},
            "result": [{"trips": 1}, {"trips": 2}, {"trips": 3}, {"trips": 100}],
        }
    )
    computed = out["computed_facts"]
    assert "summarize_distribution" in computed["tools"]
    assert any("low confidence" in fact["label"] for fact in computed["facts"])
    assert any(fact["id"].startswith("distribution_") for fact in computed["facts"])

    empty = analyze({"question": "How many trips?", "result": []})
    assert empty["computed_facts"] == {
        "facts": [],
        "charts": [],
        "tools": [],
        "notes": [],
    }

    generic = analyze(
        {
            "question": "How many trips?",
            "parsed": {"metrics": ["trips"]},
            "result": [{"label": "total", "trips": 42}],
        }
    )
    facts = generic["computed_facts"]["facts"]
    assert facts and all(fact.get("id") and fact.get("label") for fact in facts)
    json.dumps(generic["computed_facts"], allow_nan=False)


def test_analyze_why_flow_notes_missing_period_and_ranks_dimensions(demo_paths):
    no_period = analyze(
        {
            "question": "Why did trips drop?",
            "parsed": {"metrics": ["trips"]},
            "result": [{"trips": 100}],
        }
    )
    computed = no_period["computed_facts"]
    assert "No comparison period available" in computed["notes"]

    with_period = analyze(
        {
            "question": "Why did trips change in 2025?",
            "parsed": {"metrics": ["trips"]},
            "result": [{"trips": 100}],
            "required_constraints": [
                {
                    "kind": "time",
                    "table": "trips",
                    "column": "started_at",
                    "start": "2025-01-01",
                    "end": "2026-01-01",
                    "label": "2025",
                }
            ],
        }
    )
    computed = with_period["computed_facts"]
    assert "No comparison period available" not in computed["notes"]
    assert any(fact["id"] == "why_summary" for fact in computed["facts"])
    drivers = [
        fact for fact in computed["facts"] if str(fact["id"]).startswith("driver_")
    ]
    assert 1 <= len(drivers) <= 3
    assert all(
        fact.get("direction") in {"up", "down", "flat"}
        and isinstance(fact.get("evidence"), dict)
        and "unit" in fact
        for fact in computed["facts"]
    )
    json.dumps(computed, allow_nan=False)


def test_anomaly_accepts_list_of_records():
    points = detect_anomalies(
        [
            {"day": "2025-01-01", "v": 10},
            {"day": "2025-01-02", "v": 10},
            {"day": "2025-01-03", "v": 10},
            {"day": "2025-01-04", "v": 10},
            {"day": "2025-01-05", "v": 50},
        ],
        time_col="day",
        metric_col="v",
        window=4,
    )
    assert points and points[-1]["direction"] == "spike"
    assert points[-1]["label"]
