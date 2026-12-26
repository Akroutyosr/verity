import importlib.util
import json
from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient

from verity.agent.nodes import clarify
from verity.agent.runner import run_question
from verity.api.main import app
from verity.config import settings
from verity.semantic.loader import load_semantic_layer

ROOT = Path(__file__).resolve().parents[1]
LAYER_PATH = ROOT / "src" / "verity" / "semantic" / "datasets" / "bikeshare.yaml"


def _understand_json(
    *,
    intent="data",
    metrics=None,
    dimensions=None,
    filters=None,
    time_range=None,
    clarification=None,
):
    return json.dumps(
        {
            "intent": intent,
            "metrics": metrics or [],
            "dimensions": dimensions or [],
            "filters": filters or {},
            "time_range": time_range,
            "clarification": clarification,
        }
    )


def _patch_paths(monkeypatch, demo_paths, tmp_path, *, builder: bool = False):
    monkeypatch.setattr(
        "verity.agent.nodes.settings",
        replace(
            settings,
            db_path=str(demo_paths[0]),
            sql_builder_enabled=builder,
            dashboard_routing=False,
        ),
    )
    monkeypatch.setattr(
        "verity.agent.runner.settings",
        replace(
            settings,
            db_path=str(demo_paths[0]),
            checkpoint_path=str(tmp_path / "checkpoints.sqlite"),
            sql_builder_enabled=builder,
            dashboard_routing=False,
        ),
    )


def _load_run_eval():
    spec = importlib.util.spec_from_file_location("run_eval", ROOT / "evals" / "run_eval.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_api_clarify_resume_round_trip_and_thread_isolation(
    fake_llm, demo_paths, monkeypatch, tmp_path
):
    _patch_paths(monkeypatch, demo_paths, tmp_path)
    fake_llm(
        {
            "understand": _understand_json(
                intent="ambiguous", clarification="Which metric and period?"
            ),
            "match": json.dumps({"mentions": []}),
            "generate_sql": [
                "SELECT COUNT(*) AS n FROM stations",
                "SELECT COUNT(*) AS n FROM trips",
            ],
        }
    )
    client = TestClient(app)

    first = client.post("/ask", json={"question": "Show me how we are doing."})
    assert first.status_code == 200
    first_body = first.json()
    assert first_body["status"] == "needs_input"
    assert set(first_body) == {
        "contract_version",
        "notes",
        "status",
        "question",
        "options",
        "kind",
        "thread_id",
    }
    assert first_body["contract_version"] == "1"
    assert first_body["kind"] == "metric"
    assert "Which metric and period?" in first_body["question"]
    assert "trips" in first_body["options"]
    thread_a = first_body["thread_id"]

    other = client.post("/ask", json={"question": "How many stations?"})
    assert other.status_code == 200
    other_body = other.json()
    assert other_body["status"] == "answer"
    assert other_body["thread_id"] != thread_a
    assert "FROM stations" in other_body["sql"]

    resumed = client.post(
        "/resume", json={"thread_id": thread_a, "answer": "trips"}
    )
    assert resumed.status_code == 200
    resumed_body = resumed.json()
    assert resumed_body["status"] == "answer"
    assert resumed_body["thread_id"] == thread_a
    assert resumed_body["rows"] == [{"n": 305260}]
    assert resumed_body["display_rows"] == [{"n": "305,260"}]
    assert "FROM trips" in resumed_body["sql"]
    assert "LIMIT 1000" in resumed_body["executed_sql"]
    assert resumed_body["row_cap"] == 1000
    assert resumed_body["columns"] == ["n"]
    assert "total_ms" in resumed_body["timings"]


def test_one_clarification_cap_in_clarify_node():
    assert clarify(
        {
            "clarification_round": 1,
            "clarification_payload": {"question": "q", "options": ["a"], "kind": "metric"},
        }
    ) == {}


def test_followup_breakdown_merges_prior_metric_and_time(
    fake_llm, demo_paths, monkeypatch, tmp_path
):
    _patch_paths(monkeypatch, demo_paths, tmp_path)
    fake = fake_llm(
        {
            "understand": _understand_json(dimensions=["neighborhood"]),
            "followup": json.dumps({"dimensions": ["neighborhood"]}),
            "generate_sql": [
                "SELECT COUNT(*) AS n FROM trips WHERE started_at >= '2024-01-01' AND started_at < '2025-01-01'",
                "SELECT s.neighborhood, COUNT(*) AS n FROM trips t JOIN stations s ON t.start_station_id = s.station_id WHERE t.started_at >= '2024-01-01' AND t.started_at < '2025-01-01' GROUP BY s.neighborhood ORDER BY n DESC, s.neighborhood",
            ],
            "respond": "Here is the breakdown by neighborhood.",
        }
    )
    thread_id = "followup-breakdown"
    run_question("How many trips were taken in 2024?", thread_id)
    out = run_question("Now break that down by neighborhood.", thread_id)

    assert out["intent"] == "data"
    assert out["parsed"]["metrics"] == ["trips"]
    assert out["parsed"]["dimensions"] == ["neighborhood"]
    labels = [c["label"] for c in out["required_constraints"]]
    assert "group_by=stations.neighborhood" in labels
    assert "2024" in labels
    assert any(call["node"] == "followup" for call in fake.calls)
    assert out["last_request"]["metrics"] == ["trips"]
    assert out["last_request"]["dimensions"] == ["neighborhood"]
    assert out["last_request"]["time_range"] == "2024"
    assert "JOIN stations" in out["sql"]
    assert out["result"] is not None


def test_followup_changed_period_replaces_time_range(
    fake_llm, demo_paths, monkeypatch, tmp_path
):
    _patch_paths(monkeypatch, demo_paths, tmp_path)
    fake_llm(
        {
            "understand": _understand_json(time_range="2025"),
            "followup": json.dumps({"time_range": "2025"}),
            "generate_sql": [
                "SELECT COUNT(*) AS n FROM trips WHERE started_at >= '2024-01-01' AND started_at < '2025-01-01'",
                "SELECT COUNT(*) AS n FROM trips WHERE started_at >= '2025-01-01' AND started_at < '2026-01-01'",
            ],
        }
    )
    thread_id = "followup-period"
    run_question("How many trips were taken in 2024?", thread_id)
    out = run_question("Same but for 2025.", thread_id)

    time_constraints = [c for c in out["required_constraints"] if c.get("kind") == "time"]
    assert len(time_constraints) == 1
    assert time_constraints[0]["label"] == "2025"
    assert "2025-01-01" in time_constraints[0]["sql_predicate"]
    assert "2024-01-01" not in time_constraints[0]["sql_predicate"]
    assert out["parsed"]["metrics"] == ["trips"]
    assert out["last_request"]["time_range"] == "2025"


def test_followup_changed_entity_replaces_prior_entity(
    fake_llm, demo_paths, monkeypatch, tmp_path
):
    _patch_paths(monkeypatch, demo_paths, tmp_path)
    fake_llm(
        {
            "understand": _understand_json(),
            "followup": json.dumps({"entities": ["Williamsburg"]}),
            "generate_sql": [
                "SELECT COUNT(*) AS n FROM trips t JOIN stations s ON t.start_station_id = s.station_id WHERE s.neighborhood = 'Midtown' AND t.started_at >= '2025-01-01' AND t.started_at < '2026-01-01'",
                "SELECT COUNT(*) AS n FROM trips t JOIN stations s ON t.start_station_id = s.station_id WHERE s.neighborhood = 'Williamsburg' AND t.started_at >= '2025-01-01' AND t.started_at < '2026-01-01'",
            ],
        }
    )
    thread_id = "followup-entity"
    run_question("How many trips started in Midtown in 2025?", thread_id)
    out = run_question("What about Williamsburg?", thread_id)

    assert "Williamsburg" in out["resolved_entities"].values()
    assert "Midtown" not in out["resolved_entities"].values()
    labels = [c["label"] for c in out["required_constraints"]]
    assert "neighborhood=Williamsburg" in labels
    assert "neighborhood=Midtown" not in labels
    assert "2025" in labels
    assert out["last_request"]["resolved_entities"] == out["resolved_entities"]


def test_eval_runner_scores_interrupt_as_clarify(
    fake_llm, demo_paths, monkeypatch, tmp_path
):
    _patch_paths(monkeypatch, demo_paths, tmp_path)
    fake_llm(
        {
            "understand": _understand_json(
                intent="ambiguous", clarification="Which metric?"
            )
        }
    )
    run_eval = _load_run_eval()
    layer = load_semantic_layer(LAYER_PATH)
    item = {
        "id": "t-clarify",
        "question": "Show usage",
        "difficulty": "ambiguous",
        "gold_sql": None,
        "expect": "clarify",
    }
    report = run_eval.evaluate(
        [item],
        run_eval._solve_graph,
        system="graph",
        layer=layer,
        db_path=str(demo_paths[0]),
        out_dir=tmp_path,
    )
    assert report["clarify_correctness"] == 1.0
    assert report["results"][0]["predicted_kind"] == "clarify"
    assert "Which metric?" in report["results"][0]["clarification"]


def test_eval_report_has_separate_followup_section(demo_paths, tmp_path):
    run_eval = _load_run_eval()
    layer = load_semantic_layer(LAYER_PATH)
    item = {
        "id": "fu-test",
        "turns": ["How many trips?", "Break that down by neighborhood."],
        "difficulty": "followup",
        "gold_sql": "SELECT COUNT(*) AS n FROM trips",
        "expect": "answer",
    }

    def solve(item, layer, con):
        cur = con.execute(item["gold_sql"])
        cols = [d[0] for d in cur.description]
        rows = [dict(zip(cols, r)) for r in cur.fetchall()]
        return {"kind": "answer", "sql": item["gold_sql"], "valid_sql": True, "rows": rows}

    report = run_eval.evaluate(
        [item],
        solve,
        system="graph",
        layer=layer,
        db_path=str(demo_paths[0]),
        out_dir=tmp_path,
        split="followups",
    )
    assert report["followups"]["n_scripts"] == 1
    assert report["followups"]["n_turns"] == 2
    assert report["followups"]["final_turn_execution_accuracy"] == 1.0
    assert report["results"][0]["question"] == "Break that down by neighborhood."


def test_followup_month_breakdown_carries_year_and_reconciles(
    fake_llm, demo_paths, monkeypatch, tmp_path
):
    _patch_paths(monkeypatch, demo_paths, tmp_path)
    bad_sql = (
        "SELECT EXTRACT(hour FROM t.started_at) AS hour, COUNT(*) AS n "
        "FROM trips t JOIN weather_daily w ON CAST(t.started_at AS DATE) = w.date "
        "GROUP BY 1 ORDER BY 1"
    )
    generic_month_sql = (
        "SELECT date_trunc('month', started_at) AS month, COUNT(*) AS n "
        "FROM trips GROUP BY 1 ORDER BY 1"
    )
    correct_month_sql = (
        "SELECT date_trunc('month', started_at) AS month, COUNT(*) AS n "
        "FROM trips WHERE started_at >= '2025-01-01' AND started_at < '2026-01-01' "
        "GROUP BY 1 ORDER BY 1"
    )
    fake_llm(
        {
            "understand": _understand_json(metrics=["trips"], dimensions=["date"]),
            "followup": json.dumps({"time_grain": "month"}),
            "match": json.dumps({"mentions": []}),
            "generate_sql": [
                "SELECT COUNT(*) AS n FROM trips WHERE started_at >= '2025-01-01' AND started_at < '2026-01-01'",
                bad_sql,
            ],
            "repair": [generic_month_sql, correct_month_sql],
            "respond": "Here is the monthly breakdown.",
        }
    )
    thread_id = "followup-month-reconcile"
    turn1 = run_question("How many trips were taken in 2025?", thread_id)
    out = run_question("Now break that down by month.", thread_id)

    assert out["parsed"]["time_range"] == "2025"
    assert out["result"] is not None
    assert len(out["result"]) == 12
    assert set(out["result"][0]) == {"month", "n"}
    assert sum(row["n"] for row in out["result"]) == turn1["result"][0]["n"]
    assert "weather_daily" not in (out["sql"] or "")


def test_followup_carries_categorical_filter_into_breakdown(
    fake_llm, demo_paths, monkeypatch, tmp_path
):
    _patch_paths(monkeypatch, demo_paths, tmp_path)
    fake_llm(
        {
            "understand": _understand_json(metrics=["trips"], dimensions=["date"]),
            "followup": json.dumps({"time_grain": "month"}),
            "match": json.dumps({"mentions": []}),
            "generate_sql": [
                ("SELECT COUNT(*) AS n FROM trips WHERE started_at >= '2025-01-01' "
                "AND started_at < '2026-01-01' AND user_type = 'member'"),
                ("SELECT date_trunc('month', started_at) AS month, COUNT(*) AS n "
                "FROM trips WHERE started_at >= '2025-01-01' AND started_at < '2026-01-01' "
                "AND user_type = 'member' GROUP BY 1 ORDER BY 1"),
            ],
            "respond": "Here is the monthly member breakdown.",
        }
    )
    thread_id = "followup-carry-categorical"
    turn1 = run_question("How many member trips were taken in 2025?", thread_id)
    assert turn1["last_request"]["filters"]["user_type"] == "member"
    out = run_question("Now break that down by month.", thread_id)

    labels = [c["label"] for c in out["required_constraints"]]
    assert "user_type=member" in labels
    assert "2025" in labels
    assert "time_grain=month" in labels
    assert out["result"] is not None
    assert len(out["result"]) == 12
    assert sum(row["n"] for row in out["result"]) == turn1["result"][0]["n"]


def test_structured_followup_constraints_reject_unrequested_join(demo_paths):
    from verity.resolve.constraints import (
        required_tables_for_request,
        resolve_structured_constraints,
    )
    from verity.resolve.index import build_entity_index
    from verity.sql.validator import check_conformance

    db_path, _ = demo_paths
    layer = load_semantic_layer(LAYER_PATH)
    index = build_entity_index(layer, db_path)
    tcols = layer.table_columns()
    request = {
        "metrics": ["trips"],
        "dimensions": [],
        "filters": {"user_type": "member"},
        "time_range": "2025",
        "time_grain": "month",
        "entity_role": "start",
    }
    _, constraints, cat_vals = resolve_structured_constraints(
        request, {}, layer, index, db_path=str(db_path)
    )
    labels = [c["label"] for c in constraints]
    assert "user_type=member" in labels
    assert "2025" in labels
    assert "time_grain=month" in labels
    needed = required_tables_for_request(layer, request, {}, constraints)
    assert needed == {"trips"}

    bad_sql = (
        "SELECT EXTRACT(hour FROM t.started_at) AS hour, COUNT(*) AS n "
        "FROM trips t JOIN weather_daily w ON CAST(t.started_at AS DATE) = w.date "
        "GROUP BY 1"
    )
    errors = check_conformance(
        bad_sql, constraints, cat_vals, tcols, needed_tables=needed
    )
    assert any("weather_daily" in e and "not needed" in e for e in errors)
    assert any("2025-01-01" in e for e in errors)
    assert any("month time bucket" in e for e in errors)

    good_sql = (
        "SELECT date_trunc('month', started_at) AS month, COUNT(*) AS n FROM trips "
        "WHERE started_at >= '2025-01-01' AND started_at < '2026-01-01' "
        "AND user_type = 'member' GROUP BY 1 ORDER BY 1"
    )
    assert check_conformance(
        good_sql, constraints, cat_vals, tcols, needed_tables=needed
    ) == []


def test_followup_reconciliation_repairs_then_refuses_without_breakdown(
    fake_llm, demo_paths, monkeypatch, tmp_path
):
    _patch_paths(monkeypatch, demo_paths, tmp_path)
    wrong_sqls = [
        ("SELECT date_trunc('month', started_at) AS month, COUNT(*) AS n FROM trips "
        "WHERE started_at >= '2025-01-01' AND started_at < '2026-01-01' "
        "AND user_type = 'member' GROUP BY 1 ORDER BY 1"),
        ("SELECT date_trunc('month', started_at) AS month, COUNT(*) AS n FROM trips "
        "WHERE started_at >= '2025-01-01' AND started_at < '2026-01-01' "
        "AND user_type = 'casual' GROUP BY 1 ORDER BY 1"),
        ("SELECT date_trunc('month', started_at) AS month, COUNT(*) AS n FROM trips "
        "WHERE started_at >= '2025-01-01' AND started_at < '2026-01-01' "
        "AND duration_min >= 5 GROUP BY 1 ORDER BY 1"),
    ]
    repairs = [
        wrong_sqls[1],
        wrong_sqls[2],
        ("SELECT date_trunc('month', started_at) AS month, COUNT(*) AS n FROM trips "
        "WHERE started_at >= '2025-01-01' AND started_at < '2026-01-01' "
        "AND duration_min >= 10 GROUP BY 1 ORDER BY 1"),
    ]
    fake = fake_llm(
        {
            "understand": _understand_json(metrics=["trips"], dimensions=["date"]),
            "followup": json.dumps({"time_grain": "month"}),
            "match": json.dumps({"mentions": []}),
            "generate_sql": [
                ("SELECT COUNT(*) AS n FROM trips WHERE started_at >= '2025-01-01' "
                "AND started_at < '2026-01-01'"),
                wrong_sqls[0],
            ],
            "repair": repairs,
        }
    )
    thread_id = "followup-reconcile-fail"
    turn1 = run_question("How many trips were taken in 2025?", thread_id)
    out = run_question("Now break that down by month.", thread_id)

    assert out["result"] is None
    assert out["reconciliation_error"]
    assert "breakdown sums to" in out["answer"]
    assert "previous total was" in out["answer"]
    assert "|" not in out["answer"]
    repair_calls = [call for call in fake.calls if call["node"] == "repair"]
    assert len(repair_calls) == settings.max_repair_attempts
    first_prompt = repair_calls[0]["user"]
    assert "breakdown sums to" in first_prompt
    assert "previous total was" in first_prompt
    assert str(turn1["result"][0]["n"]) in first_prompt


def test_non_additive_followup_skips_reconciliation(
    fake_llm, demo_paths, monkeypatch, tmp_path
):
    _patch_paths(monkeypatch, demo_paths, tmp_path)
    fake_llm(
        {
            "understand": _understand_json(),
            "followup": json.dumps({"dimensions": ["neighborhood"]}),
            "match": json.dumps({"mentions": []}),
            "generate_sql": [
                ("SELECT AVG(duration_min) AS avg_duration_min FROM trips "
                "WHERE started_at >= '2025-01-01' AND started_at < '2026-01-01' "
                "AND duration_min >= 1"),
                ("SELECT s.neighborhood, AVG(t.duration_min) AS avg_duration_min "
                "FROM trips t JOIN stations s ON t.start_station_id = s.station_id "
                "WHERE t.started_at >= '2025-01-01' AND t.started_at < '2026-01-01' "
                "AND t.duration_min >= 1 GROUP BY s.neighborhood "
                "ORDER BY avg_duration_min DESC, s.neighborhood"),
            ],
            "respond": "Here are average durations by neighborhood.",
        }
    )
    thread_id = "followup-non-additive"
    turn1 = run_question("What was the average trip duration in 2025?", thread_id)
    out = run_question("Now break that down by neighborhood.", thread_id)

    assert turn1["result"] is not None
    assert out["result"] is not None
    assert len(out["result"]) > 1
    assert out["validation_errors"] == []
    assert out["reconciliation_error"] is None
    assert "GROUP BY" in (out["sql"] or "").upper()


def test_followups_golden_has_15_scripts_and_gold_sql_executes(demo_paths):
    import yaml

    from verity.db.connection import connect_readonly, execute_readonly
    from verity.sql.validator import validate_sql

    db_path, _ = demo_paths
    layer = load_semantic_layer(LAYER_PATH)
    items = yaml.safe_load((ROOT / "evals" / "golden" / "followups.yaml").read_text())
    assert len(items) == 15
    assert len({item["id"] for item in items}) == 15
    con = connect_readonly(db_path)
    try:
        for item in items:
            res = validate_sql(item["gold_sql"], layer.table_names(), settings.max_rows)
            assert res.ok, (item["id"], res.errors)
            rows = execute_readonly(con, res.sql)
            assert rows is not None, item["id"]
    finally:
        con.close()


def test_semantic_layer_metric_additive_flags():
    layer = load_semantic_layer(LAYER_PATH)
    assert layer.metric("trips").additive is True
    assert layer.metric("station_count").additive is True
    assert layer.metric("total_capacity").additive is True
    assert layer.metric("rainy_days").additive is True
    assert layer.metric("avg_duration_min").additive is False
    assert layer.metric("avg_trips_per_day").additive is False
    assert layer.metric("avg_capacity").additive is False
    assert layer.metric("max_capacity").additive is False



def test_deterministic_sql_cleanup_and_metric_filter_helpers():
    from verity.agent.nodes import (
        _fix_missing_breakdown_projection,
        _fix_missing_metric_filters,
        _repair_table_filter_sql,
    )

    bad = (
        "SELECT COUNT(*) AS trips FROM trips\n"
        "WHERE started_at >= '2025-01-01' AND started_at < '2026-01-01'\n"
        "JOIN stations ON trips.start_station_id = stations.station_id\n"
        "WHERE stations.neighborhood = 'Williamsburg'"
    )
    fixed = _repair_table_filter_sql(bad)
    assert "JOIN stations" in fixed
    assert fixed.count("WHERE") == 1
    assert "started_at" in fixed and "Williamsburg" in fixed

    with_filter = (
        "SELECT COUNT(*) AS trips FROM trips\n"
        "FILTER (WHERE started_at >= '2025-01-01')\n"
        "JOIN stations ON trips.start_station_id = stations.station_id\n"
        "FILTER (WHERE stations.neighborhood = 'Williamsburg')"
    )
    fixed_filter = _repair_table_filter_sql(with_filter)
    assert "FILTER (WHERE" not in fixed_filter
    assert "2025-01-01" in fixed_filter and "Williamsburg" in fixed_filter

    no_metric_filter = (
        "SELECT stations.neighborhood, AVG(trips.duration_min) AS avg_duration_min "
        "FROM trips JOIN stations ON trips.start_station_id = stations.station_id "
        "WHERE trips.user_type = 'casual' GROUP BY stations.neighborhood"
    )
    metric_fixed = _fix_missing_metric_filters(
        no_metric_filter, ["Missing metric filter trips.duration_min >= 1"]
    )
    assert "duration_min >= 1" in metric_fixed

    missing_projection = (
        "SELECT AVG(trips.duration_min) AS avg_duration_min FROM trips "
        "JOIN stations ON trips.start_station_id = stations.station_id "
        "GROUP BY stations.neighborhood"
    )
    projection_fixed = _fix_missing_breakdown_projection(
        missing_projection,
        ["Must SELECT and GROUP BY stations.neighborhood (not a different column or alias)"],
    )
    assert "neighborhood" in projection_fixed.split("FROM")[0]

    from verity.agent.nodes import _fix_time_constraints_sql

    monthly = (
        "SELECT COUNT(*) AS trips FROM trips t "
        "WHERE date_trunc('month', t.started_at) >= '2025-01' "
        "GROUP BY date_trunc('month', t.started_at)"
    )
    time_errors = [
        "Date range must be started_at >= '2025-01-01' AND started_at < '2026-01-01'",
        (
            "Must SELECT and GROUP BY the month time bucket of trips.started_at "
            "(use date_trunc('month', started_at) or EXTRACT(month FROM started_at))"
        ),
    ]
    time_fixed = _fix_missing_breakdown_projection(
        _fix_time_constraints_sql(monthly, time_errors), time_errors
    )
    assert "started_at >= '2025-01-01'" in time_fixed
    assert "AS month" in time_fixed


def test_required_tables_for_station_count_does_not_force_trips():
    from verity.resolve.constraints import required_tables_for_request

    layer = load_semantic_layer(LAYER_PATH)
    parsed = {"metrics": ["station_count"], "dimensions": [], "filters": {}}
    constraints = [
        {
            "kind": "entity",
            "table": "stations",
            "column": "neighborhood",
            "value": "Williamsburg",
            "join_on": "trips.start_station_id = stations.station_id",
        }
    ]
    assert required_tables_for_request(layer, parsed, {}, constraints) == {"stations"}


def test_conformance_rejects_unrequested_followup_time_filter():
    from verity.sql.validator import check_conformance

    tcols = {"trips": {"started_at", "duration_min"}, "stations": {"neighborhood"}}
    sql = "SELECT COUNT(*) AS n FROM trips WHERE started_at >= '2024-01-01'"
    errors = check_conformance(
        sql,
        [],
        {},
        tcols,
        time_columns={("trips", "started_at")},
    )
    assert any("Unrequested time filter" in e for e in errors)


def test_numeric_fragments_are_not_entity_mentions():
    from verity.agent.nodes import _is_numeric_mention

    assert _is_numeric_mention("1")
    assert _is_numeric_mention("14")
    assert _is_numeric_mention("2025")
    assert not _is_numeric_mention("s001")
    assert not _is_numeric_mention("14 St")


def test_sql_helpers_fix_metric_labels_and_column_typos():
    from verity.agent.nodes import (
        _fix_metric_names_in_sql,
        _fix_unknown_column_typos,
    )

    layer = load_semantic_layer(LAYER_PATH)
    sql = "SELECT SUM(trips) AS total FROM trips"
    assert _fix_metric_names_in_sql(sql, layer) == "SELECT COUNT(*) AS total FROM trips"
    typo = "SELECT COUNT(*) AS n FROM stations WHERE neighborhoods = 'Harlem'"
    fixed = _fix_unknown_column_typos(
        typo, ["unknown column: neighborhoods (did you mean: neighborhood?)"]
    )
    assert "neighborhood = 'Harlem'" in fixed
    assert "neighborhoods" not in fixed
    untouched = _fix_unknown_column_typos(
        "SELECT SUM(trips) AS total FROM trips",
        ["unknown column: trips (did you mean: trip_id?)"],
    )
    assert "SUM(trips)" in untouched
